#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5c (T8.3d): confirmatory на НЕВИДЕННЫХ документах — правило, инвариантное к свёртке.

ТЗ: docs/TZ_AT8_5c.md (r1). Машина: at8_5c-r1.
Режимы:
  (нет арг)   полный прогон: отбор holdout → 576 форвардов → статистика → артефакт
  --smoke     смоук на реальном сторе AT8_4 (4 дока) + синтетика с известным ответом,
              ничего не пишет в results/
  --selftest  только синтетика (без модели)
  --reanalyze --store <store.json>  disk-only пересчёт статистики из готового стора

Источник генерации CE: experiments/at8/AT8_4.py (fwd, shuf_perm_for, PHRASE_IDS, RND);
машина: experiments/at8/AT8_5.py (sign_test, holm, flip_null_p95, boot_ci);
критерий пина: experiments/at8/AT8_3.py (s_base_reason, T_MIN_A3, T_MAX_A3).
"""
import argparse
import glob
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))

import AT8_3 as A3            # s_base_reason, T_MIN_A3, T_MAX_A3  # noqa: E402
import AT8_4 as A4            # fwd, shuf_perm_for, PHRASE_IDS, RND, DOSES  # noqa: E402
import AT8_5 as A5            # sign_test, holm, flip_null_p95, boot_ci  # noqa: E402

MACHINE = "at8_5c-r1"
SUBREV = "r1"
EXPERIMENT = "T8.3d"
MODEL = "/data/Qwen/Qwen3.5-0.8B"
TZ_PATH = os.path.join(ROOT, "docs", "TZ_AT8_5c.md")
STORE_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5c_store.json")
ART_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5c_CE_HOLDOUT.json")
MAN_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5c_manifest.json")
LOG_OUT = os.path.join(ROOT, "logs", "AT8", "AT8_5c_run.log")
RUN_NAME = "expAT8_5c_holdout_r1"

T_MIN, T_MAX = 192, 256
N_PER_DOM = 8
DOMAIN_ORDER = ["wiki", "math", "code", "chat"]
DOSES = (2, 4, 8, 16)
N_PRIMARY = 16                     # доза primary-теста (§3.1)
ZONES = {"Z1": (0, 7), "Z2": (8, 31), "Z3": (32, 96)}
AGGS = ("mean", "median", "trimmed10", "winsor5", "w_decay")
ALPHA = 0.05
N_PERM = 2000
N_BOOT = 10000
SEED = 0
WDECAY_TAU = 16.0
MIN_S = 0.05
PINS_GLOBS = ("data/calib_pins/*__n12__*.json", "data/calib_pins/*__n16__min384__*.json",
              "data/calib_pins/*__n512__min1__max256__*.json")

# Замороженный пул (ТЗ §2, таблица). Правило отбора обязано дать РОВНО эти строки;
# расхождение — INSTRUMENT_DEFECT, а не «взять что получилось» (ревью r2, N3).
HOLDOUT_REF = (
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 8, 256, "454027660fbd8def"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 9, 256, "f406c36316bf1ece"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 10, 256, "0f7c23854a513817"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 11, 233, "aad2e724a6f0b2b6"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 6, 256, "67e96a18ef6e219b"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 7, 256, "7ab4612b12380e2b"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 8, 256, "ff94a05b394c6951"),
    ("wiki", "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 9, 256, "3573e1769b6b12e0"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 8, 256, "434b6b38ed89a3aa"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 9, 256, "d08733f8f2de3999"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 11, 256, "9f9112a38c0a686c"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 5, 256, "f68cc79fd8f40b47"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 6, 256, "64138c68af5ad929"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 9, 256, "ff9937e718f64d06"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 10, 256, "0165ab5141970eca"),
    ("math", "math___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 11, 256, "c80fe91d308cc5be"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 8, 220, "68160fc28193cbb0"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 9, 249, "824c04411947835e"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 10, 256, "91dd985bd81956a1"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 11, 256, "466d788262a32efb"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 2, 256, "a592789378f864c4"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 3, 256, "5538c33af09e2ebe"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 4, 256, "1a2cd202f7be7517"),
    ("code", "code___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 5, 256, "12b13761b5ec3707"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 8, 256, "151c4e1d52f74b3c"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 9, 256, "2586c5f321d22111"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 10, 256, "f523ef6c8588b627"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json", 11, 256, "3181ac0fa13f0491"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 12, 256, "f0014c9e4f5e1a0f"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 13, 256, "7cf9130fe4c0143a"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 14, 256, "9d33f68f85d05329"),
    ("chat", "chat___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json", 15, 256, "9348710dffa2a5b3"),
)


# ---------------------------------------------------------------- утилиты

def logline(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_OUT), exist_ok=True)
        with open(LOG_OUT, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        print(f"log: {e}", file=sys.stderr)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ids(ids):
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def _clean(o):
    """numpy → python, NaN/inf → None (не в артефакт)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump_json_atomic(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, allow_nan=False, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- trackio

def init_trackio(cfg):
    try:
        import trackio
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без тайм-меток")
        return None
    try:
        tr = trackio.init(project="prism", name=RUN_NAME, config=cfg)
        return tr
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.init: FAIL ({e})")
        return None


def tstage(tr, t0, name, **kw):
    if tr is None:
        return
    try:
        tr.log({**{"stage": name, "stage_s": round(time.time() - t0, 2)}, **kw})
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.log: {e}")


def finish_trackio(tr, t0, status, **kw):
    if tr is None:
        return
    try:
        tr.log({**{"stage": "finish", "stage_s": round(time.time() - t0, 2),
                   "status": status}, **kw})
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.finish: {e}")
    try:
        tr.finish()
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.finish: {e}")


# ---------------------------------------------------------------- holdout (ТЗ §2)

def _pin_files():
    out = []
    for g in PINS_GLOBS:
        for p in sorted(glob.glob(os.path.join(ROOT, g))):
            name = os.path.basename(p)
            if name.startswith("e16s"):
                continue
            if g.endswith("*__n12__*.json") and "__n12__" not in name:
                continue
            if g.endswith("*__n16__min384__*.json") and "__n16__min384__" not in name:
                continue
            if g.endswith("*__n512__min1__max256__*.json") and "__n512__min1__max256__" not in name:
                continue
            out.append(p)
    return out


def used_shas():
    """sha документов, участвовавших в AT8_3 (16) и AT8_4 (32)."""
    used = set()
    p3 = os.path.join(ROOT, "results", "AT8", "AT8_3_LOCALIZATION_store.json")
    with open(p3, encoding="utf-8") as f:
        s3 = json.load(f)
    for k, v in s3.items():
        if k != "__config__" and isinstance(v, dict) and "sha" in v:
            used.add(v["sha"])
    p4 = os.path.join(ROOT, "results", "AT8", "AT8_4_store.json")
    with open(p4, encoding="utf-8") as f:
        s4 = json.load(f)
    for d in s4["config"]["pool"]:
        used.add(d["sha"])
    return used


def select_holdout(tk, n_per_dom=N_PER_DOM):
    """ТЗ §2: T ∈ [192,256], s_base pass, sha не в AT8_3/AT8_4, первые `n_per_dom` на домен."""
    used = used_shas()
    taken = set(used)          # глобальная дедупликация (ТЗ §2 п.1)
    docs, report = [], []
    for dom in DOMAIN_ORDER:
        chosen = []
        for p in _pin_files():
            name = os.path.basename(p)
            if not (name.startswith(dom + "__") or name.startswith(dom + "___")):
                continue
            with open(p, encoding="utf-8") as f:
                pin = json.load(f)
            for pi, text in enumerate(pin["texts"]):
                if len(chosen) >= n_per_dom:
                    break
                ids = tk(text, truncation=True, add_special_tokens=True,
                         max_length=T_MAX)["input_ids"][:T_MAX]
                if len(ids) < T_MIN:
                    report.append(dict(domain=dom, pin=name, pin_idx=pi,
                                       decision="reject", reason=f"T={len(ids)}<{T_MIN}"))
                    continue
                h = sha_ids(ids)
                if h in taken:
                    report.append(dict(domain=dom, pin=name, pin_idx=pi,
                                       decision="reject", reason="уже выбран в пуле (дубль пина)"))
                    continue
                if h in used:
                    report.append(dict(domain=dom, pin=name, pin_idx=pi,
                                       decision="reject", reason="sha уже в AT8_3/AT8_4"))
                    continue
                why = A3.s_base_reason(ids)
                if why:
                    report.append(dict(domain=dom, pin=name, pin_idx=pi,
                                       decision="reject", reason=f"s_base: {why}"))
                    continue
                T = len(ids)
                chosen.append(dict(name=f"{dom}_{len(chosen)}", domain=dom, pin=name,
                                   pin_idx=pi, ids=list(ids), T=T, cut=T // 2,
                                   D=T - T // 2 - 1, sha=h))
                used.add(h)
                taken.add(h)
                report.append(dict(domain=dom, pin=name, pin_idx=pi,
                                   decision="holdout", name=chosen[-1]["name"], T=T))
            if len(chosen) >= n_per_dom:
                break
        if len(chosen) != n_per_dom:
            raise SystemExit(f"holdout: домен {dom} — {len(chosen)} < {n_per_dom} — стоп")
        docs.extend(chosen)
    if len(docs) != n_per_dom * len(DOMAIN_ORDER):
        raise SystemExit(f"holdout: {len(docs)} доков — стоп")
    for d in docs:
        logline(f"holdout: {d['domain']} {d['pin']} pin_idx={d['pin_idx']} "
                f"T={d['T']} sha={d['sha'][:16]}")
    return docs, report


# ---------------------------------------------------------------- стимулы (18 условий)

def build_seqs(docs):
    """ТЗ §9: {loop,text,textB,shuf}×{2,4,8,16} + ctrl + rand(16) = 18 на док."""
    by_dom = {d: [] for d in DOMAIN_ORDER}
    for doc in docs:
        by_dom[doc["domain"]].append(doc)
    seqs, perm_table, s8 = {}, {}, []
    doc_idx = {doc["name"]: i for i, doc in enumerate(docs)}

    def insert(doc, blk, tag):
        cut, T = doc["cut"], doc["T"]
        seq = list(doc["ids"][:cut]) + list(blk) + list(doc["ids"][cut:])
        if len(seq) != T + len(blk):
            raise SystemExit(f"{doc['name']} {tag}: len {len(seq)} != T+L (C2)")
        if seq[cut + len(blk):] != list(doc["ids"][cut:]):
            raise SystemExit(f"{doc['name']} {tag}: суффикс != ids[cut:] (C2)")
        return seq

    for doc in docs:
        _T = doc["T"]
        dom_docs = by_dom[doc["domain"]]
        j = dom_docs.index(doc)
        nbA = dom_docs[(j + 1) % len(dom_docs)]
        nbB = dom_docs[(j + 2) % len(dom_docs)]
        if nbA["name"] == nbB["name"]:
            raise SystemExit(f"{doc['name']}: text-сосед == textB-сосед (C2)")
        seqs[(doc["name"], "ctrl", 0)] = list(doc["ids"])
        for n in DOSES:
            Ln = 9 * n
            blk_loop = list(A4.PHRASE_IDS) * n
            if not all(blk_loop[k] == blk_loop[k + 9] for k in range(Ln - 9)):
                raise SystemExit(f"{doc['name']} n={n}: loop непериодичен (C2)")
            seqs[(doc["name"], "loop", n)] = insert(doc, blk_loop, f"loop({n})")
            perms = [A4.shuf_perm_for(doc_idx[doc["name"]], n, r) for r in range(1, n + 1)]
            perm_table[f"{doc['name']}|{n}"] = perms
            blk_shuf = [t for p in perms for t in p]
            if blk_shuf == blk_loop:
                raise SystemExit(f"{doc['name']} n={n}: shuf == loop (C2)")
            seqs[(doc["name"], "shuf", n)] = insert(doc, blk_shuf, f"shuf({n})")
            blk_text = list(nbA["ids"][:Ln])
            blk_textB = list(nbB["ids"][:Ln])
            if blk_text == blk_loop or blk_textB == blk_loop or blk_text == blk_textB:
                raise SystemExit(f"{doc['name']} n={n}: коллизия text/textB/loop (C2)")
            seqs[(doc["name"], "text", n)] = insert(doc, blk_text, f"text({n})")
            seqs[(doc["name"], "textB", n)] = insert(doc, blk_textB, f"textB({n})")
        seqs[(doc["name"], "rand", 16)] = insert(doc, list(A4.RND), "rand")
        s8.append(f"{doc['name']}: 18/18 условий (len+суффикс+коллизии) OK")
    return seqs, perm_table, s8


def run_forwards(m, torch, docs, seqs):
    """Порядок: ctrl, затем по дозе loop/…; CE на всех позициях, как AT8_4."""
    ce_data, n_fwd = {}, 0
    docs_by = {d["name"]: d for d in docs}
    order = [(d["name"], "ctrl", 0) for d in docs]
    for n in DOSES:
        for tag in ("loop", "text", "textB", "shuf"):
            order += [(d["name"], tag, n) for d in docs]
    order += [(d["name"], "rand", 16) for d in docs]
    for j, (name, tag, n) in enumerate(order):
        doc = docs_by[name]
        num_cut = doc["cut"]
        L = 0 if tag == "ctrl" else (len(A4.RND) if tag == "rand" else 9 * n)
        seq = seqs[(name, tag, n)] if tag != "ctrl" else seqs[(name, "ctrl", 0)]
        suffix_start = num_cut + L
        suffix_len = min(doc["D"] + 1, len(seq) - suffix_start)
        r = A4.fwd(m, torch, seq, suffix_start, suffix_len,
                   want_logp=False, want_h23=False)
        ce_data[(name, tag, n)] = r["ce"]
        n_fwd += 1
        if j % 32 == 0:
            logline(f"fwd {j + 1}/{len(order)} ({name} {tag}{n})")
    return ce_data, n_fwd


def ce_key(doc, tag, n):
    return f"{doc}|{tag}|{n}"


def store_from_ce(ce_data, docs, geom, perm_table):
    """Стор: ряды CE по документам (провенанс, disk-only реанализ)."""
    out = {"experiment": EXPERIMENT, "machine": MACHINE,
           "machine_subrevision": SUBREV, "model": MODEL,
           "script_sha256": sha256_file(os.path.abspath(__file__)),
           "tensor_sha256": None,
           "conds_ce": {}, "perm_table": perm_table, "docs": {}}
    for (name, tag, n), ce in ce_data.items():
        out["conds_ce"][ce_key(name, tag, n)] = ce
    for d in docs:
        out["docs"][d["name"]] = {k: d[k] for k in ("domain", "pin", "pin_idx", "T",
                                                    "cut", "D", "sha")}
    out["geometry"] = geom
    h = hashlib.sha256()
    for k in sorted(out["conds_ce"]):
        h.update(k.encode())
        h.update(np.asarray(out["conds_ce"][k], dtype="float64").tobytes())
    out["tensor_sha256"] = h.hexdigest()
    return out


def import_store(path):
    """Адаптер: стор AT8_4 (`doc|primary|tag|n`) → формат 5c (`doc|tag|n`).

    Нужен для смоука на РЕАЛЬНЫХ данных без форвардов: 5c-машина должна
    воспроизвести известный ответ аудита (mean → CE_LOCALIZED_FINITE)."""
    with open(path, encoding="utf-8") as f:
        src = json.load(f)
    docs, cc = {}, {}
    for d in src["config"]["pool"]:
        docs[d["name"]] = dict(domain=d["domain"], pin=d.get("pin", "AT8_4"),
                               pin_idx=d["pin_idx"], T=d["T"], cut=d["cut"],
                               D=d["D"], sha=d["sha"])
    for k, ce in src["conds_ce"].items():
        parts = k.split("|")
        if len(parts) != 4 or parts[1] != "primary":
            continue
        doc, _, tag, n = parts
        cc[ce_key(doc, tag, int(n))] = ce
    rec = {n: dict(domain=v["domain"], pin=v["pin"], pin_idx=v["pin_idx"],
                   T=v["T"], sha=v["sha"]) for n, v in docs.items()}
    holdout_sha = hashlib.sha256(json.dumps(
        dict(sorted(rec.items())), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return dict(experiment=EXPERIMENT, machine=MACHINE, machine_subrevision=SUBREV,
                model=MODEL, script_sha256=sha256_file(os.path.abspath(__file__)),
                conds_ce=cc, docs=docs, holdout_sha256=holdout_sha,
                source_store=path,
                source_store_sha256=sha256_file(path), n_fwd=0)


# ---------------------------------------------------------------- статистика

def agg_vec(x, how):
    x = np.asarray(x, dtype="float64")
    if how == "mean":
        return float(x.mean())
    if how == "median":
        return float(np.median(x))
    if how == "trimmed10":
        return float(stats.trim_mean(x, 0.10))
    if how == "winsor5":
        lo, hi = np.percentile(x, [5, 95])
        return float(np.clip(x, lo, hi).mean())
    if how == "w_decay":
        w = np.exp(-np.arange(x.size, dtype="float64") / WDECAY_TAU)
        return float((x * w).sum() / w.sum())
    raise ValueError(f"agg {how}")


def build(store, problems):
    """Ряды ΔT, ΔS, N, P по документам; все обрезаются до d_com сразу (C2)."""
    cc = store["conds_ce"]
    docs = store["docs"]
    geo = {}
    for name, d in docs.items():
        T, cut, D = int(d["T"]), int(d["cut"]), int(d["D"])
        if D != T - cut - 1:
            problems.append(f"C2: {name}: D != T-cut-1")
            continue
        if not (T_MIN <= T <= T_MAX):
            problems.append(f"C2: {name}: T={T} вне [{T_MIN},{T_MAX}]")
        geo[name] = dict(T=T, cut=cut, D=D, domain=d["domain"], sha=d["sha"])
    if len(geo) != len(docs):
        raise RuntimeError("C2: геометрия неполна — стоп до статистики")
    d_com = min(g["D"] for g in geo.values()) - 1
    if d_com < ZONES["Z3"][1]:
        problems.append(f"C2: d_com={d_com} < {ZONES['Z3'][1]} — Z3 вне носителя")
    L = d_com + 1
    dT, dS, nN = {n: [] for n in DOSES}, {n: [] for n in DOSES}, {n: [] for n in DOSES}
    rz = []
    for name, g in geo.items():
        T, cut = g["T"], g["cut"]
        ctrl = np.asarray(cc.get(ce_key(name, "ctrl", 0), []), dtype="float64")
        if ctrl.size != T - 1:
            problems.append(f"C2: {name}: ctrl len {ctrl.size} != {T - 1}")
            continue
        ic = cut + np.arange(L) - 1
        if ic.max() >= ctrl.size:
            problems.append(f"C2: {name}: ctrl index вне диапазона")
            continue
        ce_c = ctrl[ic]
        s_i = max(float(np.mean(ce_c[8:])), MIN_S)
        ok_doc = True
        for n in DOSES:
            arrs = {}
            for tag in ("loop", "text", "textB", "shuf"):
                a = np.asarray(cc.get(ce_key(name, tag, n), []), dtype="float64")
                if a.size != T + 9 * n - 1:
                    problems.append(f"C2: {name} {tag} n{n}: len {a.size} != {T + 9 * n - 1}")
                    ok_doc = False
                    break
                if not np.all(np.isfinite(a)):
                    problems.append(f"C2: {name} {tag} n{n}: NaN/inf")
                arrs[tag] = a
            if not ok_doc:
                break
            idx = cut + 9 * n + np.arange(L) - 1
            dT[n].append((arrs["loop"][idx] - arrs["text"][idx]) / s_i)
            dS[n].append((arrs["loop"][idx] - arrs["shuf"][idx]) / s_i)
            nN[n].append((arrs["text"][idx] - arrs["textB"][idx]) / s_i)
        if not ok_doc:
            raise RuntimeError(f"C2: {name}: неполные условия — стоп до статистики")
        ra = np.asarray(cc.get(ce_key(name, "rand", 16), []), dtype="float64")
        if ra.size != T + len(A4.RND) - 1:
            problems.append(f"C2: {name}: rand len {ra.size}")
            raise RuntimeError(f"C2: {name}: rand — стоп")
        i16 = cut + len(A4.RND) + np.arange(L) - 1
        rz.append((ra[i16] - ce_c) / s_i)
    return dict(dT={n: np.asarray(dT[n]) for n in DOSES},
                dS={n: np.asarray(dS[n]) for n in DOSES},
                nN={n: np.asarray(nN[n]) for n in DOSES},
                rz=np.asarray(rz), geo=geo, d_com=d_com)


def zone_per_doc(mats_n, z, how):
    lo, hi = ZONES[z]
    return np.asarray([agg_vec(x[lo:hi + 1], how) for x in mats_n], dtype="float64")


def compute(rows):
    """Всё, что публикуется: primary, форма (rel), INV, ΔS, нуль, контроль (ТЗ §3)."""
    dT, dS, nN, rz, _d_com = rows["dT"], rows["dS"], rows["nN"], rows["rz"], rows["d_com"]
    rng = np.random.default_rng(SEED)
    out = dict(primary={}, agg_table={}, null={}, delta_S={}, pos_control={},
               dose_profile={}, theta_pos={})

    def zone_stat(mat, n, z, how):
        pd_ = zone_per_doc(mat[n], z, how)
        nul = zone_per_doc(nN[n], z, how)
        th = A5.flip_null_p95(nul, n_perm=N_PERM, seed=SEED)
        st = A5.sign_test(pd_)
        return dict(m=float(pd_.mean()), theta=float(th), p=float(st["p"]),
                    k=int(st["k"]), n=int(st["n"]),
                    pass_abs=bool(abs(pd_.mean()) >= th), pd=pd_)

    # ---- primary: ОДИН тест — mean, Z2, доза 16 (ТЗ §3.1)
    pz = {z: zone_stat(dT, N_PRIMARY, z, "mean") for z in ZONES}
    ci = A5.boot_ci(pz["Z2"]["pd"], rng)
    m2, m3 = pz["Z2"]["m"], pz["Z3"]["m"]
    rel = (abs(m3) / abs(m2)) if m2 != 0 else None
    form = None if rel is None else ("FINITE" if rel <= 0.5 else "PERSISTENT")
    for z in ZONES:
        r = pz[z]
        out["primary"][z] = dict(k=r["k"], n=r["n"], p=r["p"], m=r["m"],
                                 theta=r["theta"], pass_abs=r["pass_abs"])
    out["primary"]["Z2"]["ci_lo"], out["primary"]["Z2"]["ci_hi"] = ci["lo"], ci["hi"]
    prim_ok = bool(out["primary"]["Z2"]["pass_abs"] and out["primary"]["Z2"]["p"] < ALPHA)
    out["primary"]["test"] = dict(zone="Z2", dose=N_PRIMARY, agg="mean",
                                  p=out["primary"]["Z2"]["p"], pass_abs=out["primary"]["Z2"]["pass_abs"],
                                  ok=prim_ok)
    out["form"] = dict(rel=rel, label=form, rule="rel=|Z3|/|Z2|; FINITE<=0.5<PERSISTENT",
                       m_Z2=m2, m_Z3=m3)

    # ---- agg_table: 5 свёрток × 3 зоны × 4 дозы (+ rel и INV по Z2/Z3 n16)
    inv_rows = {}
    for how in AGGS:
        for n in DOSES:
            for z in ZONES:
                r = zone_stat(dT, n, z, how)
                out["agg_table"][f"{how}|n{n}|{z}"] = dict(
                    m=r["m"], theta=r["theta"], p=r["p"], k=r["k"], n=r["n"],
                    pass_abs=r["pass_abs"], neg=bool(r["m"] < 0))
        m2a = out["agg_table"][f"{how}|n{N_PRIMARY}|Z2"]["m"]
        m3a = out["agg_table"][f"{how}|n{N_PRIMARY}|Z3"]["m"]
        rela = (abs(m3a) / abs(m2a)) if m2a != 0 else None
        out["agg_table"][f"{how}|n{N_PRIMARY}|rel"] = dict(rel=rela, m_Z2=m2a, m_Z3=m3a)
        rec = out["agg_table"][f"{how}|n{N_PRIMARY}|Z2"]
        inv_rows[how] = dict(
            m=rec["m"], theta=rec["theta"], neg=rec["neg"], pass_abs=rec["pass_abs"],
            rel=rela, form=None if rela is None else ("FINITE" if rela <= 0.5 else "PERSISTENT"),
            neg_ok=bool(rec["neg"]), abs_ok=bool(rec["pass_abs"]),
            form_ok=bool(rela is not None and form is not None
                         and (("FINITE" if rela <= 0.5 else "PERSISTENT") == form)))
    inv_ok = all(r["neg_ok"] and r["abs_ok"] and r["form_ok"] for r in inv_rows.values())
    out["inv"] = dict(ok=bool(inv_ok), rows=inv_rows,
                      rule="∀agg: m̄(Z2,16)<0 ∧ |m̄|≥θ ∧ form_agg==form_mean")

    # ---- нуль (3 зоны × 4 дозы, публикуется; note — если есть значимая клетка)
    nrec = {}
    for n in DOSES:
        for z in ZONES:
            pd_ = zone_per_doc(nN[n], z, "mean")
            st = A5.sign_test(pd_)
            nrec[f"n{n}|{z}"] = dict(k=st["k"], n=st["n"], p=st["p"],
                                     m=float(pd_.mean()),
                                     theta=A5.flip_null_p95(pd_, n_perm=N_PERM, seed=SEED))
    out["null"] = dict(cells=nrec,
                       any_sig=bool(any(v["p"] < ALPHA for v in nrec.values())))

    # ---- ось B (ΔS): Z2, доза 16, mean, тот же θ (ТЗ §3.5)
    ds = zone_stat(dS, N_PRIMARY, "Z2", "mean")
    out["delta_S"]["Z2"] = dict(k=ds["k"], n=ds["n"], p=ds["p"], m=ds["m"],
                                theta=pz["Z2"]["theta"],
                                pass_abs=bool(abs(ds["m"]) >= pz["Z2"]["theta"]))
    out["delta_S"]["Z2"]["ok"] = bool(out["delta_S"]["Z2"]["pass_abs"]
                                      and ds["p"] < ALPHA)

    # ---- позитивный контроль rand−ctrl (n=16), Holm-3 (контроль — отдельная семья)
    pcp = {}
    for z in ZONES:
        lo, hi = ZONES[z]
        v = np.asarray([float(np.mean(x[lo:hi + 1])) for x in rz])
        st = A5.sign_test(v)
        pcp[z] = st["p"]
        out["pos_control"][z] = dict(k=st["k"], n=st["n"], p=st["p"], m=float(v.mean()))
    pc_holm = A5.holm(pcp)
    for z in ZONES:
        out["pos_control"][z]["p_holm"] = pc_holm[z]
    out["pos_control_pass"] = bool(any(p < ALPHA for p in pc_holm.values())
                                   and all(out["pos_control"][z]["m"] > 0 for z in ZONES))

    # ---- дозо-профиль (описательный)
    for how in AGGS:
        vals = [float(zone_per_doc(dT[n], "Z2", how).mean()) for n in DOSES]
        rels = []
        for n in DOSES:
            a2 = float(zone_per_doc(dT[n], "Z2", how).mean())
            a3 = float(zone_per_doc(dT[n], "Z3", how).mean())
            rels.append(abs(a3) / abs(a2) if a2 else None)
        absv = [abs(v) for v in vals]
        out["dose_profile"][how] = dict(values=vals, abs_values=absv, rel=rels,
                                        monotone=bool(all(absv[i] <= absv[i + 1]
                                                          for i in range(len(absv) - 1))))
    for n in DOSES:
        out["theta_pos"][str(n)] = A5.flip_null_pos_p95(nN[n])
    return out


# ---------------------------------------------------------------- вердикт (ТЗ §3.3)

def decide(res):
    """ТЗ §3.4: один primary + форма по rel + INV (без голосования по зонам)."""
    prim = res["primary"]["test"]["ok"]
    inv = res["inv"]["ok"]
    form = res["form"]["label"]
    if prim and inv and form == "FINITE":
        return "CE_LOCALIZED_FINITE", f"primary ∧ INV ∧ rel={res['form']['rel']:.3f}≤0.5"
    if prim and inv and form == "PERSISTENT":
        return "CE_PERSISTENT", f"primary ∧ INV ∧ rel={res['form']['rel']:.3f}>0.5"
    if prim and not inv:
        bad = [k for k, v in res["inv"]["rows"].items()
               if not (v["neg_ok"] and v["abs_ok"] and v["form_ok"])]
        return "CE_AGG_SENSITIVE", (f"primary ∧ ¬INV (выпали: {bad}); это не «эффекта нет», "
                                    f"а зависимость утверждения от функционала — next_step §7")
    if (not prim) and inv:
        # M4 (ревью r3): neg_ok/abs_ok/form_ok по всем свёрткам уже входит в
        # inv["ok"] (см. compute: inv_ok = all(neg_ok and abs_ok and form_ok)) — двоение убрано.
        return "CE_SHIFT_PARTIAL", "¬primary ∧ INV (направление согласовано, величина < порога)"
    p = res["primary"]["test"].get("p")
    p_txt = "None" if p is None else f"{p:.4g}"      # B1: p может не считаться
    return "CE_NULL", (f"ни одно условие: primary={prim} INV={inv} form={form} p={p_txt}")


def decide_B(res):
    if "Z2" not in (res.get("delta_S") or {}):      # B1: статистика не считалась
        return "UNDETERMINED", "нет ΔS"
    z2 = res["delta_S"]["Z2"]
    if z2["ok"] and z2["m"] < 0:
        return "LOOP_SPECIFIC", f"ΔS Z2: p={z2['p']:.4g}, m={z2['m']:.4f}"
    if z2["ok"] and z2["m"] > 0:
        return "NOT_SPECIFIC", f"ΔS Z2: p={z2['p']:.4g}, m={z2['m']:+.4f}"
    return "UNDETERMINED", (f"ΔS Z2 p={z2['p']:.4g}, |m|={abs(z2['m']):.4f} "
                            f"vs θ={z2['theta']:.4f}")


# ---------------------------------------------------------------- гейты

def gate_sha(want_script_sha, want_tz_sha):
    """C_sha: скрипт/ТЗ не менялись во время прогона (sha в начале == sha в конце)."""
    got = sha256_file(os.path.abspath(__file__))
    got_tz = sha256_file(TZ_PATH) if os.path.exists(TZ_PATH) else None
    return dict(ok=(got == want_script_sha and got_tz == want_tz_sha),
                script_sha256=got, tz_sha256=got_tz,
                want_script_sha256=want_script_sha, want_tz_sha256=want_tz_sha)


def gate_holdout(docs, holdout_sha256, used, ref=HOLDOUT_REF):
    n_by_dom = {d: sum(1 for x in docs if x["domain"] == d) for d in DOMAIN_ORDER}
    bad = []
    for d in docs:
        if d["sha"] in used:
            bad.append(f"{d['name']}: sha вернулся в used")
        if not (T_MIN <= d["T"] <= T_MAX):
            bad.append(f"{d['name']}: T={d['T']} вне [{T_MIN},{T_MAX}]")
    rec = {d["name"]: dict(domain=d["domain"], pin=d["pin"], pin_idx=d["pin_idx"],
                           T=d["T"], sha=d["sha"]) for d in docs}
    recomputed = hashlib.sha256(json.dumps(
        dict(sorted(rec.items())), sort_keys=True, ensure_ascii=False
    ).encode()).hexdigest()
    got = sorted((d["domain"], d["pin"], int(d["pin_idx"]), int(d["T"]), d["sha"][:16])
                 for d in docs)
    want = sorted((r[0], r[1], int(r[2]), int(r[3]), r[4]) for r in ref)
    ref_ok = got == want
    ref_diff = [f"{g} != {w}" for g, w in zip(got, want) if g != w][:6]
    return dict(ok=(len(docs) == 32 and all(v == N_PER_DOM for v in n_by_dom.values())
                    and not bad and ref_ok),
                n_docs=len(docs), n_by_domain=n_by_dom, problems=bad,
                holdout_sha256=holdout_sha256, recomputed=recomputed,
                ref_ok=bool(ref_ok), ref_diff=ref_diff)


def gate_c2(problems):
    return dict(ok=not problems, n_problems=len(problems), problems=problems[:10])


def gate_c9(store):
    """C9: второе построение из того же стора бит-идентично."""
    p1, p2 = [], []
    a = build(store, p1)
    b = build(store, p2)
    same = True
    for n in DOSES:
        for key in ("dT", "dS", "nN"):
            same = same and np.array_equal(a[key][n], b[key][n])
    same = same and np.array_equal(a["rz"], b["rz"]) and a["d_com"] == b["d_com"]
    return dict(ok=bool(same), n_problems=len(p1), d_com=a["d_com"])


def gate_cinv():
    """C_inv: свёртки — функции ОДНОГО вектора (тождества на границах, не подгонка)."""
    const = np.full(6, 2.5)
    ok_const = all(abs(agg_vec(const, how) - 2.5) < 1e-12 for how in AGGS)
    # trimmed10 при n < 10 не режет ни одного элемента ⇒ == mean
    x = np.array([0.3, -1.2, 0.0, 5.0, -0.2, 1.1])
    ok_trim = abs(agg_vec(x, "trimmed10") - agg_vec(x, "mean")) < 1e-12
    # winsor5 == mean(clip(x, p5, p95)) по определению (ручной пересчёт)
    y = np.array([0.0, 100.0])
    lo, hi = np.percentile(y, [5, 95])
    ok_win = abs(agg_vec(y, "winsor5") - float(np.clip(y, lo, hi).mean())) < 1e-12
    # w_decay: веса монотонно убывают ⇒ на константе == const (уже покрыто), на векторе
    # передний элемент весит больше: agg([1,0]) > 0.5
    ok_dec = agg_vec(np.array([1.0, 0.0]), "w_decay") > 0.5
    ok = ok_const and ok_trim and ok_win and ok_dec
    return dict(ok=bool(ok), ok_const=bool(ok_const), ok_trim=bool(ok_trim),
                ok_win=bool(ok_win), ok_dec=bool(ok_dec))


# ---------------------------------------------------------------- синтетика (selftest)

def _synth_mats(n_docs=32, d=48, shift=0.35, seed=1):
    """Профили с швом в Z2 и без него (известный ответ)."""
    rng = np.random.default_rng(seed)
    dT = {n: [] for n in DOSES}
    nN = {n: [] for n in DOSES}
    for _ in range(n_docs):
        base = rng.normal(0, 1.0, d)
        base[8:32] -= shift
        for n in DOSES:
            dT[n].append(base + rng.normal(0, 0.6, d))
            nN[n].append(rng.normal(0, 1.0, d))
    return {n: np.asarray(dT[n]) for n in DOSES}, {n: np.asarray(nN[n]) for n in DOSES}


def _c2_store(truncate):
    """Стор из 2 доков; truncate=True — у seldocB нет `loop` (обрезанный conds_ce)."""
    T, cut = 192, 40
    D = T - cut - 1
    rng = np.random.default_rng(11)
    docs, cc = {}, {}
    for i, name in enumerate(("seldocA", "seldocB")):
        docs[name] = dict(domain="wiki", pin="SELFTEST", pin_idx=i, T=T, cut=cut, D=D,
                          sha=hashlib.sha256(name.encode()).hexdigest())
        cc[ce_key(name, "ctrl", 0)] = [float(x) for x in rng.uniform(2.0, 4.0, T - 1)]
        for n in DOSES:
            for tag in ("loop", "text", "textB", "shuf"):
                if truncate and name == "seldocB" and tag == "loop":
                    continue                     # намеренно обрезано
                cc[ce_key(name, tag, n)] = [float(x) for x in
                                            rng.uniform(2.0, 4.0, T + 9 * n - 1)]
        cc[ce_key(name, "rand", 16)] = [float(x) for x in
                                        rng.uniform(2.0, 4.0, T + len(A4.RND) - 1)]
    return dict(experiment=EXPERIMENT, machine=MACHINE, machine_subrevision=SUBREV,
                model=MODEL, docs=docs, conds_ce=cc, holdout_sha256="0" * 64,
                tensor_sha256="0" * 64, perm_table={}, source_store_sha256="0" * 64)


def selftest_c2_instrument_defect():
    """B1: designed-сценарий C2 исполняется exec'ом (не глазами).

    Обрезанный conds_ce → build() падает → статистика не считается →
    артефакт всё равно публикуется с verdict=INSTRUMENT_DEFECT.
    Путь — тот же производственный main(--reanalyze), не копия."""
    store_path = "/tmp/at8_5c_selftest_c2_store.json"
    art_path = "/tmp/at8_5c_selftest_c2.json"
    for pth in (art_path, store_path):
        if os.path.exists(pth):
            os.remove(pth)
    dump_json_atomic(_c2_store(truncate=True), store_path)
    rc = main(["--reanalyze", "--smoke", "--allow-nonholdout", "--no-trackio",
               "--store", store_path, "--out", art_path,
               "--log", "/tmp/at8_5c_selftest_c2.log"])
    art = None
    try:
        with open(art_path, encoding="utf-8") as f:
            art = json.load(f)
    except Exception as e:                          # noqa: BLE001
        print(f"selftest_c2_instrument_defect: FAIL (артефакт не записан: {e!r})")
        sys.exit(1)
    c2 = art["gates"]["C2"]
    ok = (rc == 0 and art["verdict"] == "INSTRUMENT_DEFECT"
          and art["verdict_specificity"] == "UNDETERMINED"
          and c2["ok"] is False and len(c2["problems"]) > 0 and bool(art["next_step"]))
    print(f"selftest_c2_instrument_defect: {'OK' if ok else 'FAIL'} "
          f"(rc={rc}, verdict={art['verdict']}, specificity={art['verdict_specificity']}, "
          f"C2.ok={c2['ok']}, problems={c2['problems'][:1]})")
    if not ok:
        sys.exit(1)
    return True


def selftest():
    dT, nN = _synth_mats()
    dS = {n: np.asarray(nN[n]) * 0.5 for n in DOSES}
    rz = np.asarray(nN[16]) * 0.2 + 1.0
    rows = dict(dT=dT, dS=dS, nN=nN, rz=rz, geo={}, d_com=dT[16].shape[1] - 1)
    res = compute(rows)
    lab, why = decide(res)
    ok1 = lab == "CE_LOCALIZED_FINITE" and res["inv"]["ok"] and res["form"]["label"] == "FINITE"
    # без шва → CE_NULL
    dT2, nN2 = _synth_mats(shift=0.0, seed=2)
    rows0 = dict(dT=dT2, dS={n: nN2[n] * 0.5 for n in DOSES}, nN=nN2,
                 rz=np.asarray(nN2[16]) * 0.2 + 1.0, geo={},
                 d_com=dT2[16].shape[1] - 1)
    res0 = compute(rows0)
    lab0, _ = decide(res0)
    ok2 = lab0 == "CE_NULL"
    # направленно-согласованный, но малый эффект → INV ∧ ¬Z2 → CE_SHIFT_PARTIAL
    dT3, nN3 = _synth_mats(shift=0.02, seed=3)
    rows3 = dict(dT=dT3, dS={n: nN3[n] * 0.5 for n in DOSES}, nN=nN3,
                 rz=np.asarray(nN3[16]) * 0.2 + 1.0, geo={},
                 d_com=dT3[16].shape[1] - 1)
    res3 = compute(rows3)
    lab3, _ = decide(res3)
    ok3 = lab3 in ("CE_NULL", "CE_SHIFT_PARTIAL")
    # C_inv тождества
    ok4 = gate_cinv()["ok"]
    print(f"selftest: шов → {lab} ({'OK' if ok1 else 'FAIL'}); "
          f"нуль → {lab0} ({'OK' if ok2 else 'FAIL'}); "
          f"малый → {lab3} ({'OK' if ok3 else 'FAIL'}); C_inv {'OK' if ok4 else 'FAIL'}; "
          f"INV={res['inv']['ok']} form={res['form']['label']} "
          f"primary={res['primary']['test']}")
    # B1 (ревью r3): путь INSTRUMENT_DEFECT обязан быть исполнен (AGENTS п.2);
    # последним — он переназначает LOG_OUT и может sys.exit(1).
    ok5 = selftest_c2_instrument_defect()
    ok = ok1 and ok2 and ok3 and ok4 and ok5
    print("AT8_5C_SELFTEST_OK" if ok else "AT8_5C_SELFTEST_FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reanalyze", action="store_true")
    ap.add_argument("--store", default=None)
    ap.add_argument("--import-store", default=None,
                    help="адаптировать стор AT8_4 (смоук на реальных данных, без форвардов)")
    ap.add_argument("--allow-nonholdout", action="store_true",
                    help="смоук: не считать C_holdout жёстким гейтом (данные не пул 5c)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--no-trackio", action="store_true")
    a = ap.parse_args(argv)
    global LOG_OUT
    if a.log:
        LOG_OUT = a.log
    if a.selftest:
        return selftest()
    t0 = time.time()
    cfg = dict(machine=MACHINE, machine_subrevision=SUBREV, experiment=EXPERIMENT,
               model=MODEL, seed=SEED, tz_sha256=sha256_file(TZ_PATH),
               script_sha=sha256_file(os.path.abspath(__file__)),
               started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
               device="cpu", revision=SUBREV)
    tr = None if a.no_trackio else init_trackio(cfg)
    status = "crash"
    try:
        if a.import_store:
            store = import_store(a.import_store)
            logline(f"import: {a.import_store} sha={sha256_file(a.import_store)[:16]} "
                    f"({len(store['docs'])} доков, {len(store['conds_ce'])} условий)")
            holdout_sha = store["holdout_sha256"]
            n_docs = len(store["docs"])
            holdout = store["docs"]
        elif a.reanalyze:
            path = a.store or STORE_OUT
            with open(path, encoding="utf-8") as f:
                store = json.load(f)
            logline(f"reanalyze: стор {path} sha={sha256_file(path)[:16]}")
            n_docs = len(store["docs"])
            holdout = {k: v for k, v in store["docs"].items()}
            holdout_sha = store.get("holdout_sha256")
        else:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            # fla (flash-linear-attention) тянет triton-драйвер и падает на CPU без GPU
            # («There should only be one [active driver]») — как в AT8_4.py:1661
            for _m in ("fla", "fla.ops", "fla.modules", "fla.modules.l2norm"):
                sys.modules[_m] = None
            torch.set_grad_enabled(False)
            torch.set_num_threads(6)
            tk = AutoTokenizer.from_pretrained(MODEL)
            docs, report = select_holdout(tk, 3 if a.smoke else N_PER_DOM)
            if a.smoke:
                # смоук генерации/статистики: один домен, 3 дока (соседи text/textB
                # требуют >=3 документов в домене; 18 условий × 3 = 54 форварда)
                docs = [d for d in docs if d["domain"] == DOMAIN_ORDER[0]]
            tstage(tr, t0, "holdout", n_docs=len(docs))
            geo0 = {d["name"]: dict(T=d["T"], cut=d["cut"], D=d["D"],
                                    domain=d["domain"], sha=d["sha"]) for d in docs}
            rec = {d["name"]: dict(domain=d["domain"], pin=d["pin"],
                                   pin_idx=d["pin_idx"], T=d["T"], sha=d["sha"])
                   for d in docs}
            holdout_sha = hashlib.sha256(json.dumps(
                dict(sorted(rec.items())), sort_keys=True, ensure_ascii=False
            ).encode()).hexdigest()
            seqs, perm_table, s8 = build_seqs(docs)
            logline(f"стимулы: {len(seqs)} условий, S8: {len(s8)} доков OK")
            tstage(tr, t0, "stimuli", n_seqs=len(seqs))
            m = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()
            ce_data, n_fwd = run_forwards(m, torch, docs, seqs)
            del m
            tstage(tr, t0, "forwards", n_fwd=n_fwd)
            store = store_from_ce(ce_data, docs, geo0, perm_table)
            store["holdout_sha256"] = holdout_sha
            store["pool_report"] = report
            store["n_fwd"] = n_fwd
            if a.smoke:
                out_store = "/tmp/at8_5c_smoke_store.json"
            else:
                out_store = STORE_OUT
            dump_json_atomic(store, out_store)
            logline(f"store → {out_store} (sha {sha256_file(out_store)[:16]}, "
                    f"tensor {store['tensor_sha256'][:16]}, n_fwd={n_fwd})")
            n_docs = len(store["docs"])
            holdout = store["docs"]
        tstage(tr, t0, "store")
        problems = []
        try:
            rows = build(store, problems)
            tstage(tr, t0, "rows", d_com=rows["d_com"])
            res = compute(rows)
            tstage(tr, t0, "stats")
        except RuntimeError as e:
            # данные неполны: C2 = FAIL ⇒ INSTRUMENT_DEFECT, артефакт всё равно пишется
            logline(f"C2: {e} — статистика не считается")
            problems.append(str(e))
            rows = dict(d_com=None)
            res = dict(primary={"test": dict(ok=False, p=None, pass_abs=False)},
                       inv=dict(ok=False, rows={}), form=dict(rel=None, label=None),
                       agg_table={}, null=dict(cells={}, any_sig=False),
                       delta_S={}, pos_control={}, pos_control_pass=False,
                       dose_profile={}, theta_pos={})
        used = used_shas()
        # B1 (ревью r3): при неполных данных C9 не может уронить прогон —
        # build() падает с тем же C2-дефектом, гейт просто не проходит.
        try:
            c9 = gate_c9(store)
        except (RuntimeError, KeyError, ValueError, IndexError) as e:
            c9 = dict(ok=False, n_problems=len(problems) + 1,
                      problems=[f"C9: build упал: {e}"], d_com=None)
        gates = dict(
            C_sha=gate_sha(cfg["script_sha"], cfg["tz_sha256"]),
            C_holdout=gate_holdout([dict(store["docs"][k], name=k) for k in store["docs"]],
                                   holdout_sha, used),
            C2=gate_c2(problems),
            C9=c9,
            C_inv=gate_cinv(),
            C_pos=dict(ok=bool(res["pos_control_pass"]),
                       detail={z: res["pos_control"].get(z) for z in ZONES}),
            C_null_flat=dict(ok=True, note=bool(res["null"]["any_sig"]),
                             detail=res["null"]["cells"]),
        )
        hard = ("C_sha", "C2", "C9", "C_inv", "C_pos")
        if not a.allow_nonholdout:
            hard = ("C_sha", "C_holdout", "C2", "C9", "C_inv", "C_pos")
        all_hard = all(gates[g]["ok"] for g in hard)
        tstage(tr, t0, "gates", all_hard=all_hard)
        # B1 (ревью r3): если статистика не посчитана — решалка не
        # вызывается (она падала на заглушке res), артефакт публикуется.
        if problems or not res.get("delta_S") or res["primary"]["test"].get("p") is None:
            verdict = "INSTRUMENT_DEFECT"
            why = ("; ".join(problems[:3]) if problems
                   else "статистика не посчитана (нет ΔS или p primary)")
            vb, whyb = "UNDETERMINED", "статистика не считалась (C2 FAIL)"
        elif not all_hard:
            verdict, why = "INSTRUMENT_DEFECT", "; ".join(
                f"{g}: {gates[g].get('problems') or gates[g].get('n_problems') or ''}"
                for g in hard if not gates[g]["ok"])
            vb, whyb = decide_B(res)
        else:
            verdict, why = decide(res)
            vb, whyb = decide_B(res)
        wall = round(time.time() - t0, 2)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        art = dict(
            experiment=EXPERIMENT, machine=MACHINE, machine_subrevision=SUBREV,
            model=MODEL, channel="ce_next_token",
            scope="insertion_effect_ce_confirmatory_holdout",
            estimators=dict(delta_T="loop-text", delta_S="loop-shuf",
                            null="text-textB", pos="rand-ctrl"),
            tz_sha256=cfg["tz_sha256"], script_sha256=cfg["script_sha"],
            store_sha256=(store.get("source_store_sha256") if a.import_store
                          else (sha256_file(a.store) if a.reanalyze
                                else sha256_file("/tmp/at8_5c_smoke_store.json"
                                                 if a.smoke else STORE_OUT))),
            holdout=holdout, holdout_sha256=holdout_sha,
            geometry=dict(d_com=rows["d_com"], zones=ZONES, doses=list(DOSES),
                          n_primary=N_PRIMARY, n_docs=n_docs),
            verdict=verdict, verdict_reason=why,
            next_step=(None if verdict not in ("CE_AGG_SENSITIVE", "INSTRUMENT_DEFECT",
                                              "CE_PERSISTENT")
                       else dict(kind=("gate" if verdict == "INSTRUMENT_DEFECT"
                                       else ("agg" if verdict == "CE_AGG_SENSITIVE"
                                             else "form")),
                                 what=("назвать выпавший гейт и починить прибор"
                                       if verdict == "INSTRUMENT_DEFECT" else
                                       ("назвать выпавшую свёртку и решить: смена функционала "
                                        "или новая выборка" if verdict == "CE_AGG_SENSITIVE"
                                        else "след не затухает в хвосте: проверить горизонт d>96 "
                                             "или механизм (AT8_6)")),
                                 budget_h=1.5)),
            verdict_specificity=vb, verdict_spec_reason=whyb,
            verdict_full=f"{verdict}·{vb}",
            primary=res["primary"], inv=res["inv"], form=res["form"],
            agg_table=res["agg_table"],
            dose_profile=res["dose_profile"], delta_S=res["delta_S"],
            null=res["null"], pos_control=res["pos_control"],
            theta_pos=res["theta_pos"],
            power=dict(n_docs=n_docs, alpha=ALPHA, n_perm=N_PERM, n_boot=N_BOOT,
                       k_thresholds="21/32=0.1102 22/32=0.0501 23/32=0.0201 "
                                    "24/32=0.0070 27/32=1.13e-4",
                       alpha_limit="k>=23/32 (22/32 = 0.0501 > 0.05)",
                       power_at_d84="k>=22: 0.991, k>=24: 0.941",
                       power_at_d84_k23="0.976 / 0.495 / 0.167",
                       alpha_limit_k23="k>=23/32",
                       power_at_d70="k>=22: 0.644, k>=24: 0.344",
                       power_at_d62="k>=22: 0.276, k>=24: 0.089"),
            constants=dict(alpha=ALPHA, n_perm=N_PERM, n_boot=N_BOOT, seed=SEED,
                           min_s=MIN_S, wdecay_tau=WDECAY_TAU, aggs=list(AGGS),
                           inv_rule="∀agg: m̄<0 ∧ |m̄|≥θ (Z2, n=16)"),
            gates=gates, all_hard_gates_pass=all_hard,
            memory=dict(peak_rss_mb=peak),
            wall_s=wall, log=os.path.relpath(LOG_OUT, ROOT),
            started_at=cfg["started_at"],
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        out = a.out or (ART_OUT if not a.smoke else "/tmp/at8_5c_smoke.json")
        log_bytes = None
        log_md5 = None
        if os.path.exists(LOG_OUT):
            with open(LOG_OUT, "rb") as f:
                b = f.read()
            log_bytes, log_md5 = len(b), hashlib.md5(b).hexdigest()
        art["log_bytes"] = log_bytes
        art["log_md5"] = log_md5
        art["log_md5_rule"] = ("md5 лога на момент сериализации артефакта; "
                               "маркер DONE печатается после и в md5 не входит")
        logline(f"verdict={verdict}·{vb} ({why}) INV={res['inv']['ok']} "
                f"form={res['form']['label']} rel={res['form']['rel']} "
                f"primary={res['primary']['test']}")
        dump_json_atomic(art, out)
        logline(f"artifact → {out} (sha {sha256_file(out)[:16]}), peak_rss={peak:.2f} MB")
        if not a.smoke and not a.import_store:
            man = dict(machine=MACHINE, machine_subrevision=SUBREV,
                       experiment=EXPERIMENT, artifact_sha256=sha256_file(out),
                       store_sha256=art["store_sha256"],
                       tz_sha256=art["tz_sha256"], script_sha256=art["script_sha256"],
                       holdout_sha256=holdout_sha, verdict=art["verdict"],
                       verdict_full=art["verdict_full"], inv=art["inv"]["ok"],
                       all_hard_gates_pass=all_hard, n_docs=n_docs,
                       n_fwd=store.get("n_fwd"), wall_s=wall,
                       peak_rss_mb=peak, log=art["log"],
                       built_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            dump_json_atomic(man, MAN_OUT)
            logline(f"manifest → {MAN_OUT}")
        status = "ok"
        finish_trackio(tr, t0, status, verdict=art["verdict_full"], wall_s=wall)
        logline(f"wall={wall}s peak_rss_mb={peak:.2f} AT8_5C_DONE")
        return 0
    finally:
        if status != "ok":
            finish_trackio(tr, t0, "crash")


if __name__ == "__main__":
    sys.exit(main())
