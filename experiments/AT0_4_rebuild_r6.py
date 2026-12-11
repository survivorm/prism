#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT0_4 — одноразовый rebuild артефакта (exec-review r6).

NOT REUSABLE: expectations pinned to store ab8ec0ed2df2f8c7
(full sha ab8ec0ed2df2f8c7d25fee648502236e0dc551a5beaa45e77422f8370712f2e5).
Другой store — скрипт не запустится (ассерты).

БЕЗ пере-форвардов: данные всех 112 клеток в store ab8ec0ed… (rebuild r5).
Вся логика — функции модуля experiments/AT0_4_mix.py (единый источник).

Действия (r6: «r5 ACCEPT; один обязательный фикс + M1–M6»):
 1. factor-2 (r6 §2, ОБАЯТЕЛЬНО): «4(1−cos)» → «2(1−cos)» в R2DOF_IDENTITY
    (дубли: P2_SCALE_NOTE, meta.scope, r_decomposition.identity) — код
    (endpoint_cos = 1 − r·c0/2) всегда был прав, строка — нет.
 2. M1 (build_p1): c0_stats / low_motion / reachable_frac — по testable-набору
    (не-degenerate И gnd-ok), тому же, что у P1-теста (раньше c0s без gnd-фильтра;
    denominators расходились: own_w5 в c0s, не в reach).
 3. M2: clean_no_periodic → no_period_ge90pct (own_w2: rep16 = 0.6766 < 0.90 —
    мин_period_90pct её не видит; это НЕ «clean») + sensitivity-срез no_w2
    (w1/w3/w6) — если сигнал держится, он не зависит от периодичности вообще.
 4. M5: meta.aggregation_script_sha256 (наивный запуск по meta.script_sha256 не
    воспроизводит claim — r5-модуль зафиксирован в store.meta; r6-модуль — в
    aggregation_script_sha256, цепочка в script_diff_chain).
 5. O2 (r6 §1, теорема в P1_BAND_MEANING): c0 > 4 ⇒ r ≤ 4/c0 < 1 — у unit-norm пути
    не могут быть белые приращения (кинематично, не выучено).
 6. trackio (AGENTS: обязательно для локальных CPU-прогонов): run
    at0_4_rebuild_r6, t=0 config (started_at/device/model/log/revision/script_sha/
    module_sha/seed), stage-точки, finish status=ok; atexit → status=crash.
 7. provenance.aggregation_rebuild_r6 + sha-цепочка store → claim → manifest.

M3/M4/M6 — не код, см. docs/AT0_4_EXEC_REVIEW_r6_answers.md:
  M3 — конвенция манифеста AT0_4 (standalone-стаб) ≠ AT0_1 (claim+manifest-блок):
       инвариант «manifest − manifest-блок == claim» НЕ переносится между клетками;
  M4 — retired stores (e852a4bd, ab8ec0ed) — untracked, удаление в коммите;
  M6 — decode_backend УЖЕ в token_provenance_meta («tokenizers … r4 R-c») +
       rebuild ассерт bit-identity token_provenance (ниже).

ВАЖНО: старый store (ab8ec0ed2df2f8c7) НЕ УДАЛЯЕТСЯ — untracked в git; удаление —
на этапе коммита, по команде юзера (как e852a4bd/4c0a1db2 в r4/r5).

Ассерты (до записи):
  * P4/P3/P5 — БИТ-НЕИЗМЕНЕНЫ (build_p4/build_p3_p5 r6 не тронуты);
  * P1: per_doc/synthetic_null/verdict vacuous ×3/low_motion/reachable_frac
    бит-идентичны; c0_stats = независимый пересчёт по testable-набору;
    band_meaning + теорема (r6 §1 O2);
  * P2: per_doc/verdicts/cell_verdict/cell_note/cell_relative_note бит-идентичны;
    scale_note: 2(1−cos);
  * rdec: per_cell/per_doc/per_instance/median/CI/pairwise/status/pairwise_note
    бит-идентичны; 4 старых среза sensitivity бит-идентичны; no_w2 — независимый
    пересчёт (w1/w3/w6); identity — 2(1−cos);
  * nowhere in store: «4(1−cos)» (все дубли заменены);
  * meta: aggregation_script_sha256 = sha256(модуль, r6); scope — 2(1−cos);
    doc_stratification: no_period_ge90pct (чистый набор w1/w2/w3/w6), no clean_*;
  * token_provenance / per_doc / gates / profiles / pretest_results — БИТ-НЕИЗМЕНЕНЫ
    (M6: decode-бэкенд не поменялся — ассерт);
  * changed == ровно ожидаемый набор ключей.

venv: transformers сломан параллельной сессией — модуль импортируется с
transformers-стубом (rebuild data-only, форвардов нет); decode — через `tokenizers`.
Лог: results/AT0/AT0_4_rebuild_r6.log.
"""
import atexit
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
import types

import numpy as np
import trackio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "AT0")
STORE_DIR = os.path.join(OUT_DIR, "store")
OLD_STORE = os.path.join(STORE_DIR, "ab8ec0ed2df2f8c7.json")
OLD_STORE_SHA = "ab8ec0ed2df2f8c7d25fee648502236e0dc551a5beaa45e77422f8370712f2e5"
CLAIM_JSON = os.path.join(OUT_DIR, "AT0_4_MIX.json")
MAN_JSON = os.path.join(OUT_DIR, "AT0_4_manifest.json")
REBUILD_LOG = os.path.join(OUT_DIR, "AT0_4_rebuild_r6.log")
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
RUN_NAME = "at0_4_rebuild_r6"     # конвенция trackio (trackio_migration.py: at0_4_rebuild_r5)
REVISION = "r6"

LOG = []


def logline(msg):
    LOG.append(msg)
    print(msg, flush=True)


# ── transformers-стуб (venv сломан; rebuild data-only) ─────────────────────────
try:
    import transformers  # noqa: F401
    STUBBED = False
except Exception as e:
    stub = types.ModuleType("transformers")
    stub.__version__ = "stub(venv-broken)"
    stub.AutoModelForCausalLM = object
    stub.AutoConfig = object
    sys.modules["transformers"] = stub
    STUBBED = True
    logline(f"transformers STUB (venv broken: {type(e).__name__}: {str(e).splitlines()[0]}) "
            "— data-only rebuild, форвардов нет")

# ── импорт модуля (единый источник логики) ─────────────────────────────────────
_spec = importlib.util.spec_from_file_location("at0", os.path.join(ROOT, "experiments", "at0", "AT0_4_mix.py"))
at0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(at0)

jclean, sanitize = at0.jclean, at0.sanitize
sha256_file = at0.sha256_file

MODULE_SHA = sha256_file(os.path.join(ROOT, "experiments", "at0", "AT0_4_mix.py"))

# ── trackio (AGENTS: обязательно для локальных CPU-прогонов; TRACKIO_DIR — из env) ─
T0 = time.time()
RUN = None
try:
    RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "device": "cpu",
                               "model": at0.BASE,
                               "log": REBUILD_LOG,
                               "revision": REVISION,
                               "script_sha": SELF_SHA,
                               "module_sha": MODULE_SHA,
                               "seed": 117,  # детерминированный rebuild; synthetic_null — seed 117 (модуль)
                               "old_store_sha256": OLD_STORE_SHA})
    RUN.log({"started": 1.0}, step=0.0)
except Exception as e:  # noqa: BLE001 — trackio не должен убивать rebuild
    logline(f"trackio init FAILED: {type(e).__name__}: {e} — rebuild продолжится без trackio")


def stage(name):
    if RUN is None:
        return
    RUN.log({"stage": name, "stage_s": time.time() - T0}, step=time.time() - T0)


_TK_STATUS = {"v": "running"}


def _tk_atexit():
    if RUN is None or _TK_STATUS["v"] != "running":
        return
    _TK_STATUS["v"] = "crash"
    try:
        RUN.log({"status": "crash",
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                step=time.time() - T0)
        RUN.finish()
    except Exception as e:  # noqa: BLE001 — atexit не должен убивать процесс
        print(f"trackio crash-finish failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(_tk_atexit)

logline(f"AT0_4 REBUILD r6 (exec-review r6: factor-2 identity, M1 c0_stats/testable, "
        f"M2 no_period_ge90pct + no_w2, M5 aggregation_script_sha256, O2 theorem) "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
logline(f"rebuild script sha256: {SELF_SHA}")
logline(f"experiment script sha256: {MODULE_SHA} (METRICS_VERSION={at0.METRICS_VERSION})")
assert sha256_file(OLD_STORE) == OLD_STORE_SHA, "старый store не тот — pinned sha mismatch"

store = json.load(open(OLD_STORE, encoding="utf-8"))
store_orig = copy.deepcopy(store)
pd = store["per_doc"]
seeds = store["meta"]["seeds"]
docs_run = at0.DOCS
assert sorted(pd["R0_trained_real"].keys()) == docs_run, "docs mismatch"
logline(f"docs={len(docs_run)} seeds={seeds} store-per_doc groups={len(pd)}")

# cells-минимум из store (build_p*/r_decomposition читают r/f_dc/c0/r_max/degenerate)
cells = {}
for k, docs in pd.items():
    c, i, mo = k.rsplit("_", 2)
    for nm, m in docs.items():
        cells[(c, i, mo, nm)] = {"r": m.get("r"), "f_dc": m.get("f_dc"),
                                 "c0": m.get("c0"), "r_max": m.get("r_max"),
                                 "degenerate": m.get("degenerate", False)}

gnd = store["gates"]["G_nd"]["per_instance"]
inst_not_testable = store["gates"]["G_nd"]["not_testable_instances"]
divergent = store["gates"]["G_nd"]["divergent_instances"]

# ── token_provenance (пересчёт → bit-identity; M6: decode-бэкенд не поменялся) ──
stage("load_token_provenance")
z = np.load(at0.OWN_NPZ, allow_pickle=True)
toks = {nm: np.asarray(z[f"{nm}_tok"]).ravel() for nm in docs_run}
tp = at0.token_provenance(toks)
assert tp == store["token_provenance"], "token_provenance changed (decode-бэкенд? M6)"
assert "decode_backend" in store["token_provenance_meta"], "M6: decode_backend обязан быть в meta"
period = {nm: tp[nm]["min_period_90pct"] for nm in docs_run}
assert period == {"own_w0": 1, "own_w4": 1, "own_w5": 13, "own_w7": 16,
                  "own_w1": None, "own_w2": None, "own_w3": None, "own_w6": None}, \
    f"period-карта изменилась: {period}"
logline("token_provenance: БИТ-ИДЕНТИЧЕН (M6: decode-бэкенд = "
        f"{store['token_provenance_meta']['decode_backend'].split(' (')[0]}); "
        "period-карта: w0/w4=1, w5=13, w7=16, w1/w2/w3/w6=None")

# ── 1. P4 (БЕЗ изменений r6 — бит-идентичность) ───────────────────────────────
stage("p4")
p4_new = at0.build_p4(cells, docs_run, seeds, inst_not_testable, divergent, gnd=gnd)
assert p4_new == store["prereg"]["P4_random_order_insensitive"], "P4 изменился, хотя build_p4 r6 не трогал"
logline("P4: БИТ-НЕИЗМЕНЕН (build_p4 r6 не тронут)")

# ── 2. P3/P5 (БЕЗ изменений r6 — бит-идентичность) ────────────────────────────
stage("p3p5")
p3_new, p5_new = at0.build_p3_p5(cells, docs_run)
assert p3_new == store["prereg"]["P3_R0_real_vs_mix"]
assert p5_new == store["prereg"]["P5_R0_real_vs_mix_fdc"]
logline("P3/P5: БИТ-НЕИЗМЕНЕНЫ (build_p3_p5 r6 не тронут)")

# ── 3. P1 (r6 M1: c0_stats по testable; O2: теорема в band_meaning) ───────────
stage("p1_null")
t0 = time.time()
null_rep = at0.synthetic_null_r()
logline(f"synthetic_null_r: {time.time() - t0:.1f}s (B={null_rep['B']}, seed={null_rep['seed']})")
assert null_rep["drift_smooth_walk"]["band_frac_0.75_1.5"] < 0.01
assert null_rep["drift_smooth_walk"]["r"]["median"] > 100
p1_new = at0.build_p1(cells, docs_run, seeds, inst_not_testable, divergent, null_rep, gnd=gnd)
p1_old = store["prereg"]["P1_R2_real_orthogonal_walk"]
assert p1_new["synthetic_null"] == p1_old["synthetic_null"]
for inst in [f"S{S}" for S in seeds]:
    assert p1_new[inst]["verdict"] == p1_old[inst]["verdict"] == "vacuous"
    assert p1_new[inst]["per_doc"] == p1_old[inst]["per_doc"], f"P1 per_doc {inst} изменился"
    assert p1_new[inst]["low_motion_docs_c0_le_4"] == p1_old[inst]["low_motion_docs_c0_le_4"]
    assert p1_new[inst]["reachable_frac"] == p1_old[inst]["reachable_frac"]
    assert p1_new[inst]["n_reachable"] == p1_old[inst]["n_reachable"]
    # r6 M1: c0_stats = независимый пересчёт по testable-набору
    # (не-degenerate И gnd-ok — тому же, что у P1-теста)
    c0s = [cells[("R2", inst, "real", nm)]["c0"] for nm in docs_run
           if not cells[("R2", inst, "real", nm)].get("degenerate")
           and gnd.get(f"R2_{inst}", {}).get(nm, {}).get("ok", True)]
    exp = {"median": float(np.median(c0s)), "max": float(max(c0s))}
    assert p1_new[inst]["c0_stats"] == exp, \
        f"P1 c0_stats {inst}: {p1_new[inst]['c0_stats']} vs {exp}"
assert "Теорема (r6 §1 O2)" in p1_new["band_meaning"]
assert "c0 > 4" in p1_new["band_meaning"] and "4/c0 < 1" in p1_new["band_meaning"]
assert "drift_smooth_walk r_med≈192" in p1_new["band_meaning"]
assert p1_new["band_note"] == p1_old["band_note"], "band_note не должен меняться"
logline("P1: vacuous ×3, per_doc/synthetic_null/low_motion/reachable_frac БИТ-ИДЕНТИЧНЫ; "
        "c0_stats — testable-набор (M1, w5 исключён gnd); band_meaning + теорема (O2)")

# ── 4. P2 (r6: scale_note — 2(1−cos); verdicts — не меняются) ─────────────────
stage("p2")
p2_new = at0.build_p2(cells, docs_run, seeds, inst_not_testable, divergent, gnd=gnd)
p2_old = store["prereg"]["P2_R1_R2_trunk_vs_embed"]
for inst in [f"S{S}" for S in seeds]:
    assert p2_new[inst]["verdict"] == p2_old[inst]["verdict"] == "same"
    assert p2_new[inst]["per_doc"] == p2_old[inst]["per_doc"], f"P2 per_doc {inst} изменился"
    assert p2_new[inst]["n_docs"] == p2_old[inst]["n_docs"]
assert p2_new["cell_verdict"] == p2_old["cell_verdict"] == "trunk_carries"
assert p2_new["cell_note"] == p2_old["cell_note"]
assert p2_new["cell_relative_note"] == p2_old["cell_relative_note"]
assert "2(1−cos)" in p2_new["scale_note"] and "4(1−cos)" not in p2_new["scale_note"]
assert p2_new["scale_note"] != p2_old["scale_note"], "scale_note не обновился?"
logline("P2: same ×3 + trunk_carries НЕ ИЗМЕНИЛИСЬ; scale_note: 4(1−cos) → 2(1−cos) (r6 §2)")

# ── 5. r_decomposition (r6: identity 2(1−cos) + sensitivity no_w2) ───────────
stage("rdec")
rdec = at0.build_r_decomposition(cells, docs_run, seeds, token_prov=tp, gnd=gnd)
t2r = rdec["trained_vs_random"]
t2r_old = store["r_decomposition"]["trained_vs_random"]
assert rdec["identity"] == at0.R2DOF_IDENTITY
assert "2(1−cos(u_0,u_N))/c0" in rdec["identity"] and "4(1−cos" not in rdec["identity"], rdec["identity"]
assert rdec["note"] == store["r_decomposition"]["note"]
assert rdec["per_cell"] == store["r_decomposition"]["per_cell"], "per_cell изменился?"
assert t2r["per_doc"] == t2r_old["per_doc"], "per_doc c0 изменился?"
assert t2r["per_instance"] == t2r_old["per_instance"]
assert t2r["median_ratio"] == t2r_old["median_ratio"]
assert t2r["boot_ci95"] == t2r_old["boot_ci95"]
assert t2r["n_pairs"] == 8 and t2r["n_positive"] == 8
assert t2r["pairwise"] == t2r_old["pairwise"]
assert t2r["status"] == t2r_old["status"]
assert t2r["pairwise_note"] == t2r_old["pairwise_note"]
for k, v in t2r["per_instance"].items():
    assert v["n"] == 8 and v["n_positive"] == 8 and v["sign_test_p"] == 0.0078125, f"{k}: {v}"
# независимый пересчёт per_doc c0_ratio из store.per_doc
for nm in docs_run:
    tr = pd["R0_trained_real"][nm]["c0"]
    rs = [pd[f"{c}_S{S}_real"][nm]["c0"] for c in ("R1", "R2") for S in seeds]
    exp_ratio = tr / float(np.median(rs))
    assert abs(t2r["per_doc"][nm]["c0_ratio"] - exp_ratio) < 1e-15, f"c0_ratio {nm}"
    exp_cos = 1.0 - pd["R0_trained_real"][nm]["r"] * tr / 2.0
    assert abs(t2r["per_doc"][nm]["endpoint_cos_trained"] - exp_cos) < 1e-15
# р5-срезы — бит-идентичны
sens, sens_old = t2r["sensitivity"], store["r_decomposition"]["trained_vs_random"]["sensitivity"]
for name in ("all_8", "no_period1_docs", "gnd_filtered_pairs", "no_periodic_docs"):
    assert sens[name] == sens_old[name], f"sens {name} изменился, хотя формула не тронута"
# r6 M2: no_w2 — независимый пересчёт (w1/w3/w6 — no_periodic без own_w2)
def _expect_subset(doc_list):
    per_doc_ratios, rw_s = [], []
    for nm in doc_list:
        tr = pd["R0_trained_real"][nm]["c0"]
        rr = [pd[f"{c}_S{S}_real"][nm]["c0"] for c in ("R1", "R2") for S in seeds
              if pd[f"{c}_S{S}_real"][nm].get("c0") is not None]
        per_doc_ratios.append(tr / float(np.median(rr)))
        rw_s += [tr / x for x in rr]
    return per_doc_ratios, rw_s

_no_w2_docs = [nm for nm in docs_run if period[nm] is None and nm != "own_w2"]
assert _no_w2_docs == ["own_w1", "own_w3", "own_w6"], _no_w2_docs
ratios_w2, rw_w2 = _expect_subset(_no_w2_docs)
s_w2 = sens["no_w2"]
assert s_w2["docs"] == _no_w2_docs and s_w2["n_docs"] == 3
assert s_w2["n_positive"] == int(sum(1 for x in ratios_w2 if x > 1.0)) == 3
assert s_w2["pairwise"]["n"] == len(rw_w2) and \
    s_w2["pairwise"]["n_positive"] == int(sum(1 for x in rw_w2 if x > 1.0)) == 18
assert abs(s_w2["median_ratio"] - float(np.median(ratios_w2))) < 1e-15, "no_w2 med"
assert abs(s_w2["pairwise"]["median"] - float(np.median(rw_w2))) < 1e-15, "no_w2 pw med"
assert "no_w2: 3/3" in t2r["summary_line"], t2r["summary_line"]
assert "no_w2" in sens["note"] and "0.6766" in sens["note"]
logline(f"rdec: ядро БИТ-ИДЕНТИЧНО; identity = 2(1−cos) (r6 §2); 4 р5-среза бит-идентичны; "
        f"no_w2: 3/3 (med {s_w2['median_ratio']:.4f}, pw 18/18, med {s_w2['pairwise']['median']:.4f})")

# ── 6. doc_order_provenance (БЕЗ изменений r6 — бит-идентичность) ─────────────
stage("dop")
dop = at0.build_doc_order_provenance(cells, docs_run, seeds, p4_new, tp)
assert dop == store["doc_order_provenance"], "doc_order_provenance изменился, хотя build r6 не тронут"
logline("doc_order_provenance: БИТ-НЕИЗМЕНЕН (build r6 не тронут)")

# ── 7. summary + pretest_results ──────────────────────────────────────────────
stage("summary")
summary_new = at0.build_summary(p1_new, p2_new["cell_verdict"], p3_new, p5_new, p4_new,
                                extra_note=t2r["summary_line"])
summary_old = store["verdict"]["summary"]
for frag in ("structurally unreachable", "при n=8 p<0.05 только при 8/8",
             "trained/random median ratio", "2-DoF", "trunk_carries",
             "own_w4 (6/6)", "own_w0 (2/6)", "descriptive", "sensitivity"):
    assert frag in summary_new, f"summary lacks: {frag}"
assert "no_w2: 3/3" in summary_new, "summary не несёт no_w2?"
pretest_new = {
    "P1": {k: v["verdict"] for k, v in p1_new.items()
           if isinstance(v, dict) and "verdict" in v},
    "P2": {"cell_verdict": p2_new["cell_verdict"],
           **{k: v["verdict"] for k, v in p2_new.items()
              if isinstance(v, dict) and "verdict" in v}},
    "P3": p3_new["verdict"], "P5": p5_new["verdict"],
    "P4": {k: v["verdict"] for k, v in p4_new.items()
           if isinstance(v, dict) and "verdict" in v},
    "P4_token_statistics_flags": p4_new["n_token_statistics_flags"],
}
pretest_old = store["verdict"]["pretest_results"]
assert pretest_new == pretest_old, f"pretest_results changed: {pretest_new} vs {pretest_old}"
logline("pretest_results: БИТ-НЕИЗМЕНЕН (ни один вердикт не изменился)")
logline(f"summary old: {summary_old[:200]}...\nsummary new: {summary_new[:200]}...")

# ── 8. применение + provenance ───────────────────────────────────────────────
# r6: meta.scope меняется (только формула 4→2(1−cos) внутри R2DOF_IDENTITY)
scope_old = store_orig["meta"]["scope"]
assert "4(1−cos" in scope_old, "старый scope обязан нести 4(1−cos)"
scope_new = scope_old.replace("4(1−cos", "2(1−cos")
store["meta"]["scope"] = scope_new
store["meta"]["aggregation_script_sha256"] = MODULE_SHA  # r6 M5
assert store["meta"]["script_sha256"] == store_orig["meta"]["script_sha256"]  # r4-модуль, не трогать
# r6 M2: clean_no_periodic → no_period_ge90pct (р5-блок был написан в rebuild r5)
strat = dict(store["meta"]["doc_stratification"])
assert strat["clean_no_periodic"] == ["own_w1", "own_w2", "own_w3", "own_w6"]
strat["no_period_ge90pct"] = strat.pop("clean_no_periodic")
strat["note"] = ("стратификация по token_provenance.min_period_90pct + c0 (r5 C5); "
                 "own_w7 — тоже периодический (period-16, rep16≥0.9) — в clean-наборе "
                 "ревью r5 его не учтено (р5-ответка C5); no_period_ge90pct — НЕ «clean»: "
                 "own_w2 имеет rep16 = 0.6766 < 0.90 (суб-90%-периодичность, "
                 "min_period_90pct её не видит, r6 M2); c0-headline стратифицирован в "
                 "r_decomposition.trained_vs_random.sensitivity (в т.ч. срез no_w2)")
store["meta"]["doc_stratification"] = strat
store["prereg"]["P1_R2_real_orthogonal_walk"] = p1_new
store["prereg"]["P2_R1_R2_trunk_vs_embed"] = p2_new
store["prereg"]["P3_R0_real_vs_mix"] = p3_new
store["prereg"]["P4_random_order_insensitive"] = p4_new
store["prereg"]["P5_R0_real_vs_mix_fdc"] = p5_new
store["r_decomposition"] = rdec
store["verdict"]["summary"] = summary_new
store["provenance"]["aggregation_rebuild_r6"] = {
    "script_sha256": SELF_SHA,
    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "reason": ("exec-review r6 (docs/AT0_4_EXEC_REVIEW.md): ОБЯЗАТЕЛЬНЫЙ фикс — "
               "factor-2 в строке-тождестве «4(1−cos)» → «2(1−cos)» (R2DOF_IDENTITY, "
               "дубли: P2_SCALE_NOTE, meta.scope, r_decomposition.identity); код "
               "(endpoint_cos = 1 − r·c0/2) всегда был прав, строка — нет; все "
               "endpoint_cos в store уже верны (r·c0 = 2(1−cos) проверено на R1_S13 "
               "own_w1/own_w4, см. r6-ответку §2), вердикты не тронуты. M1: P1 c0_stats/"
               "low_motion/reachable_frac — по testable-набору (не-degenerate И gnd-ok), "
               "denominators унифицированы с reach (раньше own_w5 был в c0s, но не в "
               "reach). M2: clean_no_periodic → no_period_ge90pct (own_w2: rep16 = "
               "0.6766 < 0.90 — не «clean») + sensitivity-срез no_w2 (w1/w3/w6): 3/3, "
               "pairwise 18/18. M5: meta.aggregation_script_sha256. O2: теорема c0 > 4 "
               "⇒ r ≤ 4/c0 < 1 в P1_BAND_MEANING (анти-персистентность кинематична, "
               "не выучена; формулировка для T0-аддентума). БЕЗ пере-форвардов — данные "
               "клеток из store ab8ec0ed2df2f8c7…; ни один вердикт pretest_results не "
               "изменился. M3/M4/M6 — не код (r6-ответка)"),
    "replaced_store_sha256": OLD_STORE_SHA,
    "replaced_store_name": "ab8ec0ed2df2f8c7.json",
    "old_store_retained": True,
    "old_store_note": ("ab8ec0ed2df2f8c7 НЕ удалён — untracked в git (как e852a4bd в "
                       "r5); удаление — на этапе коммита, по команде юзера"),
    "script_diff_chain": (store["meta"]["script_sha256"]
                          + " (r4-модуль, store.meta) → "
                          + "fff89220f202b905fe7ac3b57a3c405b12efb7b603f5cfcca5d5dbe4d12e14ac (r5-модуль) → "
                          + MODULE_SHA + " (r6-модуль, текущий) → " + SELF_SHA
                          + " (этот rebuild). Более ранние звенья — в provenance "
                            "aggregation_rebuild_r4/r5."),
    "s5_note": store["provenance"]["aggregation_rebuild_r4"]["s5_note"],
    "venv_note": "transformers в venv сломан параллельной сессией (huggingface-hub 2.4.0) — "
                 "rebuild с transformers-стубом; decode — через tokenizers (локальный tokenizer.json)",
    "forward_window": store["provenance"]["aggregation_rebuild"]["forward_window"],
}

# финальная сверка: изменены ТОЛЬКО ожидаемые ключи (по UNION ключей)
changed = []
for k in set(store_orig) | set(store):
    if k == "prereg":
        for kk in set(store_orig["prereg"]) | set(store["prereg"]):
            if store_orig["prereg"].get(kk) != store["prereg"].get(kk):
                changed.append(f"prereg.{kk}")
    elif k == "verdict":
        for kk in set(store_orig["verdict"]) | set(store["verdict"]):
            if store_orig["verdict"].get(kk) != store["verdict"].get(kk):
                changed.append(f"verdict.{kk}")
    elif k == "meta":
        for kk in set(store_orig["meta"]) | set(store["meta"]):
            if store_orig["meta"].get(kk) != store["meta"].get(kk):
                changed.append(f"meta.{kk}")
    elif store_orig.get(k) != store.get(k):
        changed.append(k)
expected = sorted(["prereg.P1_R2_real_orthogonal_walk", "prereg.P2_R1_R2_trunk_vs_embed",
                   "verdict.summary", "provenance",
                   "meta.scope", "meta.aggregation_script_sha256", "meta.doc_stratification",
                   "r_decomposition"])
assert sorted(changed) == expected, f"unexpected changes: {sorted(changed)} vs {expected}"
logline(f"store diff: только {sorted(changed)}")
assert store["token_provenance"] == store_orig["token_provenance"]
assert store["per_doc"] == store_orig["per_doc"] and store["gates"] == store_orig["gates"]
assert store["profiles"] == store_orig["profiles"]
assert store["doc_order_provenance"] == store_orig["doc_order_provenance"]
assert store["verdict"]["pretest_results"] == store_orig["verdict"]["pretest_results"]
# r6 §2: «4(1−cos)» нигде в новом store (кроме provenance.reason — там старая строка
# цитируется как фикс, это легитимное вхождение)
store_noprov = jclean({k: v for k, v in store.items() if k != "provenance"})
new_blob_check = json.dumps(store_noprov, ensure_ascii=False, sort_keys=True)
assert "4(1−cos" not in new_blob_check, "в store (вне provenance) остался «4(1−cos»"
assert "4(1−cos)» → «2(1−cos)»" in store["provenance"]["aggregation_rebuild_r6"]["reason"]
logline("«4(1−cos)» в новом store: только цитата в provenance.reason (дубли заменены на 2(1−cos))")

# ── 9. sha-цепочка (старый store НЕ удаляется) ────────────────────────────────
stage("write_chain")
store_j = jclean(store)
blob = json.dumps(store_j, ensure_ascii=False, sort_keys=True)
store_sha = hashlib.sha256(blob.encode()).hexdigest()
assert store_sha != OLD_STORE_SHA, "store sha unchanged — rebuild не применился?"
store_path = os.path.join(STORE_DIR, store_sha[:16] + ".json")
with open(store_path, "w") as f:
    f.write(blob)
logline(f"store: {store_path} (sha {store_sha[:16]})")

claim = {"meta": store["meta"], "gates": store["gates"], "per_doc": store["per_doc"],
         "prereg": store["prereg"], "verdict": store["verdict"],
         "token_provenance": store["token_provenance"],
         "token_provenance_meta": store["token_provenance_meta"],
         "r_decomposition": rdec, "doc_order_provenance": dop,
         "store": {"path": os.path.relpath(store_path, OUT_DIR), "sha256": store_sha}}
claim_j = jclean(claim)
claim_blob = json.dumps(claim_j, ensure_ascii=False, sort_keys=True)
with open(CLAIM_JSON, "w") as f:
    f.write(claim_blob)
logline(f"claim: {CLAIM_JSON}")

man = {"manifest": {"claim_sha256": hashlib.sha256(claim_blob.encode()).hexdigest(),
                    "store_sha256": store_sha,
                    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "aggregation_rebuild": True,
                    "aggregation_rebuild_r3": True,
                    "aggregation_rebuild_r4": True,
                    "aggregation_rebuild_r5": True,
                    "aggregation_rebuild_r6": True,
                    "retired_stores": ["f1cc7265dd40c874.json (deleted in rebuild r3; in git 61483f3)",
                                       "4c0a1db2e7984621.json (deleted in rebuild r4 commit)",
                                       "e852a4bd88c92649.json (retained on disk; delete at commit)",
                                       "ab8ec0ed2df2f8c7.json (retained on disk; delete at commit)"]}}
with open(MAN_JSON, "w") as f:
    json.dump(sanitize(man), f, indent=1)
logline(f"manifest: {MAN_JSON}")

# ── самосверка записанного ───────────────────────────────────────────────────
assert hashlib.sha256(open(store_path, "rb").read()).hexdigest() == store_sha, "store file sha"
assert json.load(open(CLAIM_JSON, encoding="utf-8"))["store"]["sha256"] == store_sha, "claim.store.sha256"
m2 = json.load(open(MAN_JSON, encoding="utf-8"))["manifest"]
assert m2["claim_sha256"] == hashlib.sha256(open(CLAIM_JSON, "rb").read()).hexdigest(), "manifest.claim_sha256"
assert m2["store_sha256"] == store_sha, "manifest.store_sha256"
assert os.path.exists(OLD_STORE), "старый store должен быть сохранён (untracked!)"
logline("sha-цепочка: store==имя, claim.store==store, manifest.claim==claim, manifest.store==store")
logline("старый store СОХРАНЁН (untracked, удаление — в коммите): ab8ec0ed2df2f8c7.json")
logline("AT0_4 REBUILD r6 DONE")

with open(REBUILD_LOG, "w") as f:
    f.write("\n".join(LOG) + "\n")
log_md5 = hashlib.md5(open(REBUILD_LOG, "rb").read()).hexdigest()

# ── trackio: финиш (status=ok, log md5) ───────────────────────────────────────
if RUN is not None:
    _TK_STATUS["v"] = "ok"
    RUN.log({"status": "ok", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "duration_s": time.time() - T0, "log_md5": log_md5,
             "store_sha256": store_sha[:16]}, step=time.time() - T0)
    RUN.finish()
print(f"\nrun log: {REBUILD_LOG} (md5 {log_md5}); trackio run: {RUN_NAME}")
