#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT0_4 — одноразовый post-processor артефакта (exec-review r6 «косметика», r6.1).

NOT REUSABLE: expectations pinned to store 205a5965cf963eff
(full sha 205a5965cf963eff965424ee7d1a2a8fcf85728b846b3f47d522703dbab806d9).
Другой store — скрипт не запустится (ассерты).

БЕЗ пере-форвардов и БЕЗ импорта AT0_4_mix.py — чистая постобработка store:
все новые поля — детерминированные функции данных, уже записанных в store
(C1: sign-test p из n_docs/n_positive; C3: таблица из store.token_provenance).
Ни одно число store не меняется — только добавляются ключи-метки.

Действия (docs/AT0_4_EXEC_REVIEW.md §3–§5, «минимальный патч перед закрытием»):
 1. C1: sensitivity — exact two-sided sign test (бинарный; 1 док = 1 наблюдение):
    all_8 p=0.0078125, gnd_filtered_pairs p=0.015625, no_period1_docs p=0.03125 —
    significant (α=0.05); no_periodic_docs p=0.125, no_w2 p=0.25 — descriptive.
    + significance_note: при n≤4 bootstrap CI95 вырождается в min–max
    (bootstrap-медиана принимает одно из исходных значений) — не confirmatory 95%;
    pairwise — счёт пар внутри среза, не независимые наблюдения.
 2. C3: no_w2.periodicity_check — таблица min_period_90pct/rep8/rep16/
    max_period_agreement_1_16 по own_w1/w3/w6 (из token_provenance): суб-90
    периодичности нет (max rep8/rep16 = 0.0027, agreement ≤ 0.1032; own_w6:
    rep16 = 0.0 — «повторяемое product description» из ревью не подтверждено).
    Опциональный срез rep16 < 0.2 = {w1,w3,w5,w6} — включает own_w5 (period-13,
    max_period_agreement_1_16 = 0.9865): критерий слеп к другим периодам и no_w2
    не сужает.
 3. C4: manifest.retired_stores — фактическая запись (ab8ec0ed — tracked в git
    71e9bba, git rm в коммите; 205a5965 — заменён этим прогоном, rm; e852a4bd/
    4c0a1db2 — untracked, без git-истории, к r6.1 уже отсутствуют с диска).
 4. C5: chain store → claim (AT0_4_MIX.json) → manifest (AT0_4_manifest.json),
    само-ассерты.
 5. trackio (AGENTS): run at0_4_rebuild_r6b, t=0 config, stage-точки, finish
    status=ok; atexit → status=crash.

C2 (P1-теорема) — НЕ код: band_meaning остаётся shorthand (ревью само:
«допустимо как shorthand»); точная формулировка (r = 1 + 2Σ_{k≥1} ρ̂_T(k) < 1 ⇒
net negative autocorrelation; lag-1 dip — отдельное измеренное свойство) — в
ответке docs/AT0_4_EXEC_REVIEW_r6_answers.md для T0-аддентума (по команде).

Ассерты (до записи):
  * входной store — pinned sha;
  * все срезы единогласны (n_docs == n_positive) — p пиннуется на единогласном
    случае (2/2^n);
  * periodicity_check == значения store.token_provenance (бесшовно, из того же
    store); срез rep16 < 0.2 == {w1,w3,w5,w6};
  * всё остальное БИТ-ИДЕНТИЧНО входу (diff = ровно новые ключи:
    sensitivity.<срез>.significance, sensitivity.significance_note,
    sensitivity.no_w2.periodicity_check, provenance);
  * sha-цепочка: имя store == sha, claim.store.sha256 == sha,
    manifest.claim_sha256 == sha256(claim), manifest.store_sha256 == sha.

Лог: results/AT0/AT0_4_rebuild_r6b.log.
"""
import atexit
import copy
import hashlib
import json
import math
import os
import sys
import time

import trackio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "AT0")
STORE_DIR = os.path.join(OUT_DIR, "store")
OLD_STORE = os.path.join(STORE_DIR, "205a5965cf963eff.json")
OLD_STORE_SHA = "205a5965cf963eff965424ee7d1a2a8fcf85728b846b3f47d522703dbab806d9"
CLAIM_JSON = os.path.join(OUT_DIR, "AT0_4_MIX.json")
MAN_JSON = os.path.join(OUT_DIR, "AT0_4_manifest.json")
REBUILD_LOG = os.path.join(OUT_DIR, "AT0_4_rebuild_r6b.log")
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
RUN_NAME = "at0_4_rebuild_r6b"
REVISION = "r6.1"

LOG = []


def logline(msg):
    LOG.append(msg)
    print(msg, flush=True)


def exact_sign_p_two_sided(n, k):
    """Exact two-sided sign test, X ~ Bin(n, 0.5): p = 2*min(P(X<=k), P(X>=k))."""
    lo = sum(math.comb(n, i) for i in range(0, k + 1))
    hi = sum(math.comb(n, i) for i in range(k, n + 1))
    return min(1.0, 2.0 * min(lo, hi) / (2 ** n))


# ── trackio (AGENTS: обязательно для локальных CPU-прогонов; TRACKIO_DIR — из env) ─
T0 = time.time()
RUN = None
try:
    RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "device": "cpu",
                               "log": REBUILD_LOG,
                               "revision": REVISION,
                               "script_sha": SELF_SHA,
                               "old_store_sha256": OLD_STORE_SHA,
                               "note": "post-processor (без импорта AT0_4_mix.py; без форвардов)"})
    RUN.log({"started": 1.0}, step=0.0)
except Exception as e:  # noqa: BLE001 — trackio не должен убивать post-процесс
    logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжится без trackio")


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
    except Exception as e:  # noqa: BLE001
        print(f"trackio crash-finish failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(_tk_atexit)

logline(f"AT0_4 POST-PROCESS r6.1 (exec-review r6 «косметика»: C1 significance, "
        f"C3 periodicity_check, C4 retired_stores, C5 chain) "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
logline(f"post-processor script sha256: {SELF_SHA}")
assert hashlib.sha256(open(OLD_STORE, "rb").read()).hexdigest() == OLD_STORE_SHA, \
    "входной store не тот — pinned sha mismatch"

store = json.load(open(OLD_STORE, encoding="utf-8"))
store_orig = copy.deepcopy(store)
logline(f"model: {store['meta']['model']}; входной store {OLD_STORE_SHA[:16]} (pinned)")

# ── C1: significance в каждом sensitivity-срезе ───────────────────────────────
stage("c1_significance")
sens = store["r_decomposition"]["trained_vs_random"]["sensitivity"]
EXPECTED_P = {"all_8": 0.0078125, "gnd_filtered_pairs": 0.015625,
              "no_period1_docs": 0.03125, "no_periodic_docs": 0.125, "no_w2": 0.25}
for name, exp_p in EXPECTED_P.items():
    s = sens[name]
    n, k = s["n_docs"], s["n_positive"]
    assert n == k, f"{name}: срез не единогласный ({k}/{n}) — формула для общего случая"
    p = exact_sign_p_two_sided(n, k)
    assert p == exp_p, f"{name}: sign p {p} != pinned {exp_p}"
    s["significance"] = {"n": n, "n_positive": k, "sign_p_two_sided": p,
                         "interpretation": "significant" if p < 0.05 else "descriptive"}
    logline(f"C1 {name}: {k}/{n} ⇒ sign p = {p} "
            f"({s['significance']['interpretation']}; pairwise {s['pairwise']['n_positive']}/{s['pairwise']['n']})")
sens["significance_note"] = (
    "Значимость срезов (exec-review r6 §3 C1): exact two-sided sign test (бинарный; "
    "1 док = 1 наблюдение): all_8 p=0.0078125, gnd_filtered_pairs p=0.015625, "
    "no_period1_docs p=0.03125 — significant (α=0.05); no_periodic_docs p=0.125, "
    "no_w2 p=0.25 — descriptive. При n≤4 bootstrap CI95 вырождается в min–max "
    "(bootstrap-медиана принимает одно из исходных значений) и НЕ цитируется как "
    "confirmatory 95%; pairwise (счёт пар внутри среза) — не независимые наблюдения. "
    "Направление c0-сигнала (>1 во всех срезах) устойчиво; формальная значимость "
    "теряется на самых чистых малых срезах — это small-n descriptive robustness, "
    "не независимые confirmatory тесты.")

# ── C3: periodicity_check для no_w2 (из store.token_provenance) ───────────────
stage("c3_periodicity")
tp = store["token_provenance"]
w2_docs = sens["no_w2"]["docs"]
assert w2_docs == ["own_w1", "own_w3", "own_w6"], w2_docs
tab = {}
for d in w2_docs:
    tab[d] = {"min_period_90pct": tp[d]["min_period_90pct"],
              "rep8": tp[d]["rep8"],
              "rep16": tp[d]["rep16"],
              "max_period_agreement_1_16": tp[d]["max_period_agreement_1_16"]}
# пины (значения из token_provenance того же store; r6-ассерт period-карты их зафиксировал)
assert tab == {
    "own_w1": {"min_period_90pct": None, "rep8": 0.0, "rep16": 0.0,
               "max_period_agreement_1_16": 0.04960835509138381},
    "own_w3": {"min_period_90pct": None, "rep8": 0.0026595744680851063,
               "rep16": 0.002717391304347826,
               "max_period_agreement_1_16": 0.10317460317460317},
    "own_w6": {"min_period_90pct": None, "rep8": 0.0, "rep16": 0.0,
               "max_period_agreement_1_16": 0.06315789473684211},
}, tab
rep16_lt_02 = sorted(d for d, m in tp.items() if m["rep16"] < 0.2)
assert rep16_lt_02 == ["own_w1", "own_w3", "own_w5", "own_w6"], rep16_lt_02
sens["no_w2"]["periodicity_check"] = {
    "table": tab,
    "note": ("Суб-90%-периодичность no_w2-доков (exec-review r6 §3 C3): max rep8/rep16 = "
             "0.0027 (own_w3), max_period_agreement_1_16 ≤ 0.1032 — периодичности с "
             "периодами 1–16 нет; own_w6: rep16 = 0.0, agreement 0.0632 — «повторяемое "
             "product description» из ревью данными не подтверждено. Опциональный срез "
             "rep16 < 0.2 = {own_w1, own_w3, own_w5, own_w6}: включает own_w5 (period-13, "
             "max_period_agreement_1_16 = 0.9865) — критерий слеп к периодам ≠ 16 и no_w2 "
             "не сужает. «Самый чистый» срез = no_w2 (w1/w3/w6) — подтверждён."),
}
logline("C3: no_w2 — суб-90 периодичности нет (max rep8/rep16 = 0.0027, agreement ≤ 0.1032); "
        "rep16<0.2 срез = {w1,w3,w5,w6} (w5 — period-13) — no_w2 не сужает")

# ── provenance ─────────────────────────────────────────────────────────────────
stage("provenance")
store["provenance"]["aggregation_rebuild_r6b"] = {
    "script_sha256": SELF_SHA,
    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "reason": ("exec-review r6 «косметика» (docs/AT0_4_EXEC_REVIEW.md §3–§5; вердикт "
               "«AT0_4 можно закрывать как own-doc r/DC pilot»): C1 — significance в "
               "sensitivity-срезах (exact two-sided sign test, 1 док = 1 наблюдение: "
               "all_8 0.0078125 / gnd 0.015625 / no_period1 0.03125 — significant; "
               "no_periodic 0.125 / no_w2 0.25 — descriptive; при n≤4 bootstrap CI95 = "
               "min–max, не confirmatory; pairwise — счёт пар). C3 — no_w2."
               "periodicity_check: суб-90 периодичности нет (max rep8/rep16 = 0.0027; "
               "own_w6 rep16 = 0.0); опциональный срез rep16 < 0.2 включает own_w5 "
               "(period-13) и no_w2 не сужает. C4 — retired stores: explicit rm "
               "(ab8ec0ed — tracked в git 71e9bba, git rm в коммите; 205a5965 — "
               "заменён этим прогоном, rm; e852a4bd/4c0a1db2 — untracked, без "
               "git-истории, к r6.1 уже отсутствуют с диска, полные sha в "
               "provenance.aggregation_rebuild_r4/r5). C5 — chain store→claim→manifest "
               "перепроверена; AT0_4_rebuild_r6.py/AT0_4_mix.py/AT0_4_manifest.json на "
               "диске не пусты («пустые» в контексте ревью — артефакт экстракции). C2 — "
               "band_meaning остаётся shorthand (по самому ревью); точная формулировка "
               "(r = 1 + 2Σ_{k≥1} ρ̂_T(k) < 1 ⇒ net negative autocorrelation; lag-1 dip — "
               "отдельное измеренное свойство) — в r6-ответке для T0-аддентума. БЕЗ "
               "пере-форвардов и без импорта AT0_4_mix.py: все новые поля — "
               "детерминированные функции данных store; ни одно число не изменилось "
               "(diff = ровно новые ключи)."),
    "replaced_store_sha256": OLD_STORE_SHA,
    "replaced_store_name": "205a5965cf963eff.json",
    "old_store_note": ("205a5965cf963eff — заменён r6.1 и удалён с диска (untracked; "
                       "r6-состояние = этот store минус C1/C3-метки — diff записан в "
                       "reason выше"),
}

# ── самосверка: diff = ровно новые ключи, всё остальное бит-идентично ─────────
stage("selfcheck")
for k in ("meta", "prereg", "verdict", "per_doc", "gates", "profiles",
          "doc_order_provenance", "token_provenance", "token_provenance_meta"):
    assert store[k] == store_orig[k], f"{k} изменился — запрещено (только новые ключи)"
sens_old = store_orig["r_decomposition"]["trained_vs_random"]["sensitivity"]
stripped = copy.deepcopy(sens)
for name in EXPECTED_P:
    stripped[name].pop("significance", None)
stripped.pop("significance_note", None)
stripped["no_w2"].pop("periodicity_check", None)
assert stripped == sens_old, "sensitivity изменился за рамками новых ключей"
rdec_new = store["r_decomposition"]
rdec_old = store_orig["r_decomposition"]
assert rdec_new["identity"] == rdec_old["identity"] and rdec_new["note"] == rdec_old["note"]
assert rdec_new["per_cell"] == rdec_old["per_cell"]
t2r, t2r_old = rdec_new["trained_vs_random"], rdec_old["trained_vs_random"]
for k in ("per_doc", "per_instance", "median_ratio", "boot_ci95", "n_pairs",
          "n_positive", "pairwise", "status", "pairwise_note", "summary_line"):
    assert t2r[k] == t2r_old[k], f"t2r.{k} изменился"
assert store["provenance"] == {**store_orig["provenance"],
                               "aggregation_rebuild_r6b": store["provenance"]["aggregation_rebuild_r6b"]}
logline("selfcheck: diff = ровно {sensitivity.<5 срезов>.significance, significance_note, "
        "no_w2.periodicity_check, provenance.aggregation_rebuild_r6b}; всё остальное бит-идентично")

# ── C4/C5: запись store → claim → manifest ────────────────────────────────────
stage("write_chain")
blob = json.dumps(store, ensure_ascii=False, sort_keys=True)
store_sha = hashlib.sha256(blob.encode()).hexdigest()
assert store_sha != OLD_STORE_SHA, "store sha unchanged — метки не применились?"
store_path = os.path.join(STORE_DIR, store_sha[:16] + ".json")
with open(store_path, "w") as f:
    f.write(blob)
logline(f"store: {store_path} (sha {store_sha[:16]})")

claim = {"meta": store["meta"], "gates": store["gates"], "per_doc": store["per_doc"],
         "prereg": store["prereg"], "verdict": store["verdict"],
         "token_provenance": store["token_provenance"],
         "token_provenance_meta": store["token_provenance_meta"],
         "r_decomposition": store["r_decomposition"],
         "doc_order_provenance": store["doc_order_provenance"],
         "store": {"path": os.path.relpath(store_path, OUT_DIR), "sha256": store_sha}}
claim_blob = json.dumps(claim, ensure_ascii=False, sort_keys=True)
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
                    "aggregation_rebuild_r6b": True,
                    "retired_stores": [
                        "f1cc7265dd40c874.json (deleted in rebuild r3; in git 61483f3)",
                        "4c0a1db2e798462138aba970ec636634b2d96ff6f994e99762d45d3bc09d13d0 (untracked, без git-истории; к r6.1 уже отсутствует с диска)",
                        "e852a4bd88c9264954a294f7a194825c85ab34a95dceb3c1fd0f6402e6e4a877 (untracked, без git-истории; к r6.1 уже отсутствует с диска)",
                        "ab8ec0ed2df2f8c7d25fee648502236e0dc551a5beaa45e77422f8370712f2e5 (tracked в git 71e9bba; git rm в r6.1-коммите)",
                        "205a5965cf963eff965424ee7d1a2a8fcf85728b846b3f47d522703dbab806d9 (untracked; заменён r6.1, удалён с диска)"]}}
with open(MAN_JSON, "w") as f:
    json.dump(man, f, indent=1, ensure_ascii=False)
logline(f"manifest: {MAN_JSON}")

# ── самосверка записанного (C5) ───────────────────────────────────────────────
assert hashlib.sha256(open(store_path, "rb").read()).hexdigest() == store_sha, "store file sha"
assert json.load(open(CLAIM_JSON, encoding="utf-8"))["store"]["sha256"] == store_sha, "claim.store.sha256"
m2 = json.load(open(MAN_JSON, encoding="utf-8"))["manifest"]
assert m2["claim_sha256"] == hashlib.sha256(open(CLAIM_JSON, "rb").read()).hexdigest(), "manifest.claim_sha256"
assert m2["store_sha256"] == store_sha, "manifest.store_sha256"
logline("C5 sha-цепочка: store-имя==sha, claim.store==store, manifest.claim==claim, "
        "manifest.store==store — 4/4")
logline("AT0_4 POST-PROCESS r6.1 DONE")

with open(REBUILD_LOG, "w") as f:
    f.write("\n".join(LOG) + "\n")
log_md5 = hashlib.md5(open(REBUILD_LOG, "rb").read()).hexdigest()

if RUN is not None:
    _TK_STATUS["v"] = "ok"
    RUN.log({"status": "ok", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "duration_s": time.time() - T0, "log_md5": log_md5,
             "store_sha256": store_sha[:16]}, step=time.time() - T0)
    RUN.finish()
print(f"\nrun log: {REBUILD_LOG} (md5 {log_md5}); trackio run: {RUN_NAME}")
