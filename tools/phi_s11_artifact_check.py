"""Проверка скачанного артефакта S11 против ТЗ: полнота сетки, провенанс, маркер, sha.

Отвечает на вопрос «артефакт вообще годен для интерпретации», не интерпретируя числа.
Версии: r1-артефакт (s11_version отсутствует) — прежние проверки; r2c (s11_version=="r2c")
— плюс проверки TZ_S11_fix_r2c.md §7: U1 (pilot_ref), U2/U3 (live identity/multiset),
U4 (synth_recovery), U5 (plans_sha256), U6 (perm_meta 8 полей), U7 (z_excluded),
U9 (live_ladder), deg_frac ≤ 0.25, rows_phi_from, T ≥ 22 у всех r2c-доков.
Запуск: .venv/bin/python tools/phi_s11_artifact_check.py [--json PATH]
"""
import argparse
import hashlib
import json
import os
import sys

AP = argparse.ArgumentParser()
AP.add_argument("--json", default="results/kaggle_out/phi-s11/results/theory_phi/s11.json")
A = AP.parse_args()

if not os.path.exists(A.json):
    sys.exit(f"нет артефакта {A.json}")
raw = open(A.json, "rb").read()
d = json.loads(raw)
sha = hashlib.sha256(raw).hexdigest()
problems, notes = [], []
IS_R2C = d.get("s11_version") == "r2c"
STAGE_EXPECTED = "s11r2c" if IS_R2C else "s11"

need_top = ["stage", "started_at", "finished_at", "duration_s", "device", "budget_s",
            "stage_sha256_16", "ks", "arms", "k_main", "rows0", "seed", "maxlen", "ndoc",
            "truncated", "errors", "models"]
for k in need_top:
    if k not in d:
        problems.append(f"нет поля {k}")
if d.get("stage") != STAGE_EXPECTED:
    problems.append(f"stage={d.get('stage')!r} (ожидалось {STAGE_EXPECTED})")
if d.get("ndoc") != 8:
    problems.append(f"ndoc={d.get('ndoc')} (ожидалось 8)")
if d.get("ks") != [1, 2, 4, 8]:
    problems.append(f"ks={d.get('ks')}")
arms = d.get("arms") or []
for arm in ("topk_nosink", "topk_all", "win", "rand", "shufrows"):
    if arm not in arms:
        problems.append(f"нет плеча {arm}")

# ---- r2c: топ-уровневые поля провенанса (TZ §7)
if IS_R2C:
    for k in ("s11_version", "r2c_mode", "arms_r2c", "rows_phi_from", "n_model",
              "pilot_ref", "mde_inputs", "seed_r2c"):
        if k not in d:
            problems.append(f"r2c: нет поля {k}")
    if d.get("rows_phi_from") != {"win": 4, "pair34": 4, "pair25": 5, "pair14": 4,
                                   "pair23": 4, "perm_w4": 4, "perm_w4k": 4, "perm_w4s": 4}:
        problems.append(f"r2c: rows_phi_from={d.get('rows_phi_from')} не совпадает с ТЗ §2.2/§3.1 (ROWMIN_arm)")
    pf = d.get("pilot_ref") or {}
    if pf.get("path") and not os.path.exists(pf["path"]):
        problems.append(f"r2c: pilot_ref.path не существует: {pf.get('path')}")
    elif pf.get("path"):
        psha = hashlib.sha256(open(pf["path"], "rb").read()).hexdigest()
        if psha != pf.get("sha256"):
            problems.append(f"r2c: sha256 пилота {psha[:16]} != pilot_ref.sha256 {str(pf.get('sha256'))[:16]}")
    mi = d.get("mde_inputs") or {}
    for k in ("sd_perm", "sd_shape", "P", "n"):
        if k not in mi:
            problems.append(f"r2c: mde_inputs без {k}")
    for mn in ("gpt2-124M", "opt-125m", "SmolLM2-1.7B"):
        if (mi.get("sd_perm") or {}).get(mn) is None:
            problems.append(f"r2c: mde_inputs.sd_perm нет для {mn}")

for name, m in (d.get("models") or {}).items():
    for k in ("mid_layer", "attn_impl", "dtype", "transformers", "torch", "hf_path", "duration_s"):
        if k not in m:
            problems.append(f"{name}: нет поля {k}")
    if m.get("attn_impl") != "eager":
        notes.append(f"{name}: attn_impl={m.get('attn_impl')} (ожидался eager — иначе нет карт внимания)")
    docs = m.get("docs") or {}
    # full-режим: корпусные доки r2c-only (без r1-плеч) — r1-сетка проверяется по остальным
    r1_docs = {dn: x for dn, x in docs.items() if not x.get("r2c_only")}
    n_docs = len(r1_docs)
    if n_docs != 8:
        problems.append(f"{name}: r1-доков {n_docs}, ожидалось 8")
    base_ok = sum(1 for x in r1_docs.values() if isinstance((x.get("base") or {}).get("phi"), (int, float)))
    if base_ok < n_docs:
        problems.append(f"{name}: base φ только у {base_ok}/{n_docs} доков")
    for arm in ("topk_nosink", "topk_all", "win"):
        got = sum(1 for x in r1_docs.values()
                  if all(isinstance(((x.get("arms") or {}).get(arm) or {}).get(str(k)), (int, float))
                         for k in (1, 2, 4, 8)))
        if got < n_docs:
            problems.append(f"{name}/{arm}: полная сетка k у {got}/{n_docs} доков")
    if any(x.get("n_sel_ok") is False for x in r1_docs.values()):
        problems.append(f"{name}: n_sel_ok=False (структура |sel| нарушена)")
    if not any(k.startswith("shift_") for k in (m.get("fp32") or {})):
        notes.append(f"{name}: fp32-контроль отсутствует/не посчитан (гейт G3 не измерен)")
    if ((m.get("desc") or {}).get("sink_share_all") is None):
        notes.append(f"{name}: sink_share_all не посчитан")
    if m.get("win1swap_phi") is None:
        notes.append(f"{name}: win1swap не посчитан (гейт G5 не измерен)")

    # ---- r2c: модельный блок (TZ §7: U2..U9)
    if IS_R2C:
        r2c = m.get("r2c") or {}
        if not r2c:
            problems.append(f"{name}: нет r2c-блока")
            continue
        for k in ("n_docs_r2c", "docs", "per_doc", "axis_a", "axis_b", "deg_frac",
                  "dist_stats", "floor_frac", "w_gap_med", "live", "perm_meta"):
            if k not in r2c:
                problems.append(f"{name}: r2c без {k}")
        n_r2c = r2c.get("n_docs_r2c") or 0
        if n_r2c < 1:
            problems.append(f"{name}: n_docs_r2c={n_r2c} (нет r2c-доков)")
        for k in ("perm_w4", "perm_w4k", "perm_w4s"):
            if k not in (r2c.get("axis_a") or {}):
                problems.append(f"{name}: axis_a без {k}")
        for k in ("P34_minus_P25", "P23_minus_P14", "P25_minus_P14", "P34_minus_P23"):
            if k not in (r2c.get("axis_b") or {}):
                problems.append(f"{name}: axis_b без {k}")
        # live-цепочка (U2/U3): bf16 — ОТНОСИТЕЛЬНОЕ ≤ 1e-3 (TZ §6.2(a), как в машине);
        # fp32 — 0. Ревью r2c.3 MAJOR-2: стадия пишет "torch.bfloat16" — подстроки "bf16" нет;
        # р3 MINOR-1: чекер отражает правило машины (rel, fallback на absolute без rel-поля),
        # чтобы годный по машине bf16-артефакт не блокировался чекером.
        live = r2c.get("live") or {}
        _dt = str(m.get("dtype", "")).lower()
        is_bf16 = ("bfloat" in _dt) or ("bf16" in _dt)
        idv = live.get("identity_max_dev")
        if idv is None:
            problems.append(f"{name}: live.identity_max_dev отсутствует")
        elif is_bf16:
            idrel = live.get("identity_max_dev_rel")
            if idrel is not None:
                if idrel > 1e-3:
                    problems.append(
                        f"{name}: live.identity_max_dev_rel={idrel} > 1e-3 "
                        f"(TZ §6.2(a), относительное)")
            elif idv > 1e-3:
                problems.append(
                    f"{name}: live.identity_max_dev={idv} > 1e-3 "
                    f"(bf16, нет rel-поля — абсолютный fallback)")
        elif idv > 0.0:
            problems.append(f"{name}: live.identity_max_dev={idv} > 0.0 (целочисленная маска нарушена)")
        msd = live.get("multiset_dev")
        if msd is None:
            problems.append(f"{name}: live.multiset_dev отсутствует")
        elif msd > 1e-6:
            problems.append(f"{name}: live.multiset_dev={msd} > 1e-6 (перестановка не сохраняет мультимножество)")
        pm = r2c.get("perm_meta") or {}
        for k in ("mechanism", "P", "identity_max_dev", "multiset_dev", "live_ladder",
                  "plans_sha256", "synth_recovery", "z_excluded"):
            if k not in pm:
                problems.append(f"{name}: perm_meta без {k} (нужно 8 полей, U6)")
        if not pm.get("plans_sha256"):
            problems.append(f"{name}: perm_meta.plans_sha256 пуст (U5)")
        sr = pm.get("synth_recovery") or {}
        if sr.get("max_abs_err") is None or sr.get("max_abs_err") > sr.get("tol", 0.05):
            problems.append(f"{name}: synth_recovery не восстанавливает Δ_true (U4): {sr}")
        if pm.get("live_ladder") and isinstance(pm["live_ladder"], dict) and "error" not in pm["live_ladder"]:
            for f in ("0.25", "0.50", "1.00"):
                if f not in pm["live_ladder"]:
                    problems.append(f"{name}: live_ladder без дозы {f} (U9)")
        # deg_frac — дескриптор (TZ §3.3: печатается, гейтом не является; win/perm_w4k = 1.0 по построению)
        for arm, v in (r2c.get("deg_frac") or {}).items():
            if v is not None and v > 0.25 and arm not in ("win", "perm_w4k", "perm_w4s"):
                notes.append(f"{name}: deg_frac[{arm}]={v} > 0.25 — проверить, что не дегенеративное плечо")
        # T ≥ 22 у всех r2c-доков (phi_of_hidden требует kmax+12 = 22 строк; ROWMIN max = 5 у pair25)
        for dn, doc in (r2c.get("per_doc") or {}).items():
            t = doc.get("T")
            if t is None or t < 22:
                problems.append(f"{name}: r2c-док {dn} T={t} < 22 (фи-фит не сходим)")
            ph = doc.get("phi") or {}
            for arm in ("win", "pair34", "pair25", "pair14", "pair23",
                        "perm_w4", "perm_w4k", "perm_w4s"):
                if not isinstance(ph.get(arm), (int, float)):
                    problems.append(f"{name}: r2c-док {dn} без phi[{arm}]")

errs = d.get("errors") or {}
marker_txt = "S11_DONE" if d.get("ok") else "S11_FAIL"
log = os.path.join(os.path.dirname(A.json), "..", "..", "..", "s11.log")
log_found = os.path.exists(log) and "S11_DONE" in open(log, errors="ignore").read()

print(f"артефакт: {A.json}\nsha256: {sha}\nsha16: {sha[:16]}  stage_sha256_16: {d.get('stage_sha256_16')}")
print(f"версия: {d.get('s11_version', 'r1')}  stage: {d.get('stage')}")
print(f"маркер в артефакте: ok={d.get('ok')} -> {marker_txt}; маркер в логе: {log_found}")
print(f"device={d.get('device')} duration={d.get('duration_s')}s truncated={d.get('truncated')} "
      f"models={list((d.get('models') or {}))} errors={len(errs)}")
if errs:
    notes.append(f"errors в артефакте: {list(errs)[:8]}")
for n in notes:
    print(f"  НЕТОЧНО/ЗАМЕТКА: {n}")
for p in problems:
    print(f"  БЛОКЕР: {p}")
print("\nИТОГ:", "АРТЕФАКТ ГОДЕН" if not problems else f"НЕ ГОДЕН ({len(problems)} блокеров)")
sys.exit(0 if not problems else 1)
