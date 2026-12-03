#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5f — RECOMMENDATIONS §9: R4 + R5 + R6 (один скрипт, три независимые фазы).

R4 (at8_5f-r1): 4 внутренних окна соседей × дозы {8,16} — 256 fwd
    (docs/TZ_AT8_5f.md). Вопрос: «открытие документа» ли конфаундер нуля N̄?
R5 (at8_5g-r1): двух-целевой 2×2 (блок P2/rand × цель doc-cont/phrase-cont), n=4
    — 128 fwd (docs/TZ_AT8_5g.md). Механизмы (attraction vs drift) + S(d).
R6 (at8_5h-r1): 3 фразы (P/P2/P3) × 4 дозы × 32 дока — 384 fwd
    (docs/TZ_AT8_5h.md). «Эффект фразы» vs «эффект этой фразы».

Режимы:
  --phase r4|r5|r6|all            форварды → сторы (чекпоинт каждые 32, resume)
  --smoke                          1 док на фазу, /tmp-сторы, ничего в results/
  --reanalyze [r4|r5|r6|all]      disk-only статистика → claims (C3 fail-loud)

Источники (disk-only, sha-пины): 5c-стор (ctrl/s_i/text/textB/rand16),
5d-стор (P2|n), 5e-стор (rand|2/4/8). Holdout == 5c (C2, 32/32).
Строки p_doc/r_doc (R5, n=4) и ph2 (R6) — идентичные последовательности 5e —
C3-кросс-чек пер-док < 0.01 (fail-loud).
Ревью R1 (docs/dynamic/AT8_5FGH_REVIEW_R1.md): субревизия r1.1 (M1–M4, m1–m9;
ТЗ v1.1).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))

import AT8_3 as A3        # RND, RND_SHA  # noqa: E402
import AT8_4 as A4        # fwd, PHRASE_IDS, P2_IDS, P2_CANDS  # noqa: E402
import AT8_5 as A5        # boot_ci  # noqa: E402
import AT8_5c as A5C      # select_holdout, MODEL  # noqa: E402

MODEL = A5C.MODEL
S5C = os.path.join(ROOT, "results", "AT8", "AT8_5c_store.json")
S5D = os.path.join(ROOT, "results", "AT8", "AT8_5d_store.json")
S5E = os.path.join(ROOT, "results", "AT8", "AT8_5e_store.json")
S5C_SHA = "6d207fca42840f1224b26c6f9456599f7b67f013f902d2f8cc66221afac9bb2a"
S5D_SHA = "fde91c71eb45c538a4b39225fea05af3aa57a8196368dbc36ecfe5d7902cf370"
S5E_SHA = "54cc532e30b5280e12e45df29922ee6e56fef362c6aba6e5e826d2337c574866"
S5D_ART = os.path.join(ROOT, "results", "AT8", "AT8_5d_CE_CONTENT.json")  # артефакт 5d-машины (d_com)
_L5D = None


def get_l5d():
    """L5D = d_com + 1 — длина окна продолжения 5d (факт из артефакта машины, не константа)."""
    global _L5D
    if _L5D is None:
        _L5D = int(json.load(open(S5D_ART, encoding="utf-8"))["geometry"]["d_com"]) + 1
    return _L5D


PHRASE_IDS = list(A4.PHRASE_IDS)
P2_IDS = list(A4.P2_IDS)
P3 = " The project will be completed before the end."
P3_IDS = [561, 2313, 668, 381, 7888, 1518, 279, 809, 13]   # TZ_AT8_5h §2 (проверено)
RND = list(A3.RND)

NEB_OFFS = (1, 2, 3, 4)
DOSES_R4 = (8, 16)
R5_N = 4
DOSES_R6 = (2, 4, 8, 16)
LWIN = 32        # окно R5/R6: позиции продолжения d = 0..31 (своё окно; первичное 5d — W_seam [8,23])
LCONT = 36       # окно продолжения фразы (P2*4), только R5
MIN_S = 0.05
B_BOOT = 10000
SEED = 0
CKPT_EVERY = 32
C3_TOL_DOC = 0.01      # per-doc (TZ_AT8_5g §5, TZ_AT8_5h §6)
C3_TOL_MACRO = 0.005

PHASES = ("r4", "r5", "r6")
MACHINES = {"r4": "at8_5f-r1", "r5": "at8_5g-r1", "r6": "at8_5h-r1"}
SUBREV = "r1.2"   # r1.1 — ревью R1 (M1–M4, m1–m9); r1.2 — self-audit: τ-флаг, win_note (только дескрипторы)
TZ = {
    "r4": os.path.join(ROOT, "docs", "TZ_AT8_5f.md"),
    "r5": os.path.join(ROOT, "docs", "TZ_AT8_5g.md"),
    "r6": os.path.join(ROOT, "docs", "TZ_AT8_5h.md"),
}
STORES = {ph: os.path.join(ROOT, "results", "AT8", f"AT8_5f_{ph.upper()}_store.json")
          for ph in PHASES}
CLAIMS = {ph: os.path.join(ROOT, "results", "AT8", f"AT8_5f_{ph.upper()}_VERDICT.json")
          for ph in PHASES}
RUN_NAMES = {ph: f"expAT8_5f_{ph}_r1" for ph in PHASES}
LOG_OUT = os.path.join(ROOT, "logs", "AT8", "AT8_5f_run.log")

_log_buf = []


def logline(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    _log_buf.append(line)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    sys.path.insert(0, ROOT)
    from tools.artifact_io import dump_json_atomic as dja
    dja(obj, path)


def init_trackio(cfg, name):
    try:
        import trackio
    except Exception as e:
        logline(f"trackio: недоступен ({e}) — прогон без тайм-меток")
        return None
    try:
        tr = trackio.init(project="prism", name=name, config=cfg)
        logline(f"trackio: {name}")
        return tr
    except Exception as e:
        logline(f"trackio.init: FAIL ({e})")
        return None


def tstage(tr, t0, name, **kw):
    if tr is None:
        return
    try:
        tr.log({**kw, "stage": name, "stage_s": round(time.time() - t0, 1)})
    except Exception as e:
        logline(f"trackio.log: {e}")


def finish_trackio(tr, t0, status, **kw):
    if tr is None:
        return
    try:
        tr.log({**kw, "t": round(time.time() - t0, 1), "finished_at":
                time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status})
        tr.finish()
    except Exception as e:
        logline(f"trackio.finish: {e}")


# ----------------------------- стимулы -----------------------------

def _grams4(ids):
    return set(tuple(ids[j:j + 4]) for j in range(len(ids) - 3))


def pick_p3(tk, pool_ids):
    """TZ_AT8_5h §2: первый из P2_CANDS[1:] с (а) 9 токенами, (б) ни одного общего
    4-грамма с P и P2, (в) не 9-граммная подстрока holdout-дока. Детерминированно."""
    banned = _grams4(PHRASE_IDS) | _grams4(P2_IDS)
    for c in A4.P2_CANDS[1:]:
        ids = list(tk(c, add_special_tokens=False)["input_ids"])
        if len(ids) != 9:
            continue
        if _grams4(ids) & banned:
            continue
        t9 = tuple(ids)
        if any(t9 in [tuple(f[j:j + 9]) for j in range(len(f) - 8)] for f in pool_ids):
            continue
        return c, ids
    raise SystemExit("P3: ни один кандидат не прошёл (9 токенов / 4-граммы / "
                     "подстрока) — стоп")


def neighbor_of(doc, docs, off):
    dom = [d for d in docs if d["domain"] == doc["domain"]]
    j = dom.index(doc)
    return dom[(j + off) % len(dom)]


def build_seqs_r4(docs):
    """(doc, off, n): doc[:cut] + nb[T_nb//4 : T_nb//4+9n] + doc[cut:] (TZ_AT8_5f §2/§3)."""
    seqs, ok = {}, []
    for doc in docs:
        cut, T = doc["cut"], doc["T"]
        for off in NEB_OFFS:
            nb = neighbor_of(doc, docs, off)
            start = nb["T"] // 4
            for n in DOSES_R4:
                L = 9 * n
                if start + L > nb["T"]:
                    raise SystemExit(f"R4 {doc['name']} off{off} n={n}: "
                                     f"окно {start}+{L} > T_nb={nb['T']} — стоп")
                blk = list(nb["ids"][start:start + L])
                if blk == list(doc["ids"][cut:cut + L]):
                    raise SystemExit(f"R4 {doc['name']} off{off} n={n}: "
                                     f"блок == своё продолжение — стоп")
                if (blk == list(P2_IDS) * n or blk == list(PHRASE_IDS) * n
                        or blk == list(RND[:L])):
                    raise SystemExit(f"R4 {doc['name']} off{off} n={n}: "
                                     f"блок == фраза/шум — стоп")
                seq = list(doc["ids"][:cut]) + blk + list(doc["ids"][cut:])
                if len(seq) != T + L:
                    raise SystemExit(f"R4 {doc['name']} off{off} n={n}: "
                                     f"len {len(seq)} != {T + L} — стоп")
                if seq[cut + L:] != list(doc["ids"][cut:]):
                    raise SystemExit(f"R4 {doc['name']} off{off} n={n}: "
                                     f"суффикс != ids[cut:] — стоп")
                key = f"{doc['name']}|nb{off}|{n}"
                seqs[key] = seq
                ok.append(key)
    return seqs, ok


def build_seqs_r5(docs):
    """4 клетки × 32 (TZ_AT8_5g §2): P2B/R4B блоки, цель = док или фраза."""
    P2B = list(P2_IDS) * R5_N
    R4B = list(RND[:9 * R5_N])
    if P2B == R4B:
        raise SystemExit("R5: P2B == R4B — стоп")
    seqs, ok = {}, []
    for doc in docs:
        cut, _T = doc["cut"], doc["T"]
        cont = list(doc["ids"][cut:])
        for cell, blk in (("p_doc", P2B), ("r_doc", R4B),
                          ("p_cont", P2B), ("r_cont", R4B)):
            tail = cont if cell in ("p_doc", "r_doc") else list(P2B)
            if cell in ("p_doc", "r_doc") and blk == cont[:len(blk)]:
                raise SystemExit(f"R5 {doc['name']} {cell}: блок == префикс "
                                 f"продолжения — стоп")
            seq = list(doc["ids"][:cut]) + blk + tail
            if len(seq) != cut + len(blk) + len(tail):
                raise SystemExit(f"R5 {doc['name']} {cell}: len {len(seq)} — стоп")
            if seq[cut + len(blk):] != tail:
                raise SystemExit(f"R5 {doc['name']} {cell}: суффикс != tail — стоп")
            key = f"{doc['name']}|{cell}|{R5_N}"
            seqs[key] = seq
            ok.append(key)
    return seqs, ok


def build_seqs_r6(docs):
    """(ph1=P, ph2=P2, ph3=P3) × {2,4,8,16} × 32 (TZ_AT8_5h §3/§4)."""
    phrases = {"ph1": PHRASE_IDS, "ph2": P2_IDS, "ph3": P3_IDS}
    # фразы попарно не пересекаются (никакой общей 9-граммы)
    for k1, i1 in phrases.items():
        for k2, i2 in phrases.items():
            if k1 >= k2:
                continue
            if tuple(i1) in [tuple((i2 * 4)[j:j + 9]) for j in range(9 * 4 - 8)]:
                raise SystemExit(f"R6: {k1} — подстрока {k2}*4 — стоп")
    # m7: перепроверка правила выбора P3 на стор-уровне (4-граммное условие было
    # только в pick_p3, билдер его не проверял)
    if _grams4(P3_IDS) & (_grams4(PHRASE_IDS) | _grams4(P2_IDS)):
        raise SystemExit("R6: у P3 общий 4-грамм с P/P2 — нарушение правила "
                         "выбора (б) — стоп")
    seqs, ok = {}, []
    for doc in docs:
        cut, T = doc["cut"], doc["T"]
        for k, ids in phrases.items():
            # фраза — не подстрока дока (9-грамма)
            t9 = tuple(ids)
            fids = doc["ids"]
            if t9 in [tuple(fids[j:j + 9]) for j in range(len(fids) - 8)]:
                raise SystemExit(f"R6 {doc['name']} {k}: фраза — подстрока дока — стоп")
            for n in DOSES_R6:
                L = 9 * n
                blk = list(ids) * n
                if blk == list(doc["ids"][cut:cut + L]):
                    raise SystemExit(f"R6 {doc['name']} {k} n={n}: "
                                     f"блок == своё продолжение — стоп")
                seq = list(doc["ids"][:cut]) + blk + list(doc["ids"][cut:])
                if len(seq) != T + L:
                    raise SystemExit(f"R6 {doc['name']} {k} n={n}: "
                                     f"len {len(seq)} != {T + L} — стоп")
                if seq[cut + L:] != list(doc["ids"][cut:]):
                    raise SystemExit(f"R6 {doc['name']} {k} n={n}: "
                                     f"суффикс != ids[cut:] — стоп")
                key = f"{doc['name']}|{k}|{n}"
                seqs[key] = seq
                ok.append(key)
    return seqs, ok


BUILDERS = {"r4": build_seqs_r4, "r5": build_seqs_r5, "r6": build_seqs_r6}


def order_r4(docs):
    return [f"{d['name']}|nb{off}|{n}" for n in DOSES_R4 for off in NEB_OFFS
            for d in docs]


def order_r5(docs):
    return [f"{d['name']}|{cell}|{R5_N}" for cell in ("p_doc", "r_doc",
            "p_cont", "r_cont") for d in docs]


def order_r6(docs):
    return [f"{d['name']}|{k}|{n}" for k in ("ph1", "ph2", "ph3")
            for n in DOSES_R6 for d in docs]


ORDERS = {"r4": order_r4, "r5": order_r5, "r6": order_r6}


def geo_r4(docs):
    return {
        "window_rule": ("start = T_nb // 4 (четверть соседа); блок = "
                        "nb[start:start+9n]; первичное окно — W_seam d=8..23 (как в 5d)"),
        "offsets": list(NEB_OFFS),
        "doses": list(DOSES_R4),
        "win": [8, 23],
        "starts": {f"{d['name']}|nb{off}": neighbor_of(d, docs, off)["T"] // 4
                   for d in docs for off in NEB_OFFS},
        "neighbors": {d["name"]: {f"nb{off}": neighbor_of(d, docs, off)["name"]}
                      for d in docs for off in NEB_OFFS},
    }


def geo_r5(docs):
    return {
        "n": R5_N,
        "P2B": list(P2_IDS) * R5_N,
        "R4B": list(RND[:9 * R5_N]),
        "cells": {
            "p_doc": "doc[:cut] + P2B + doc[cut:]",
            "r_doc": "doc[:cut] + R4B + doc[cut:]",
            "p_cont": "doc[:cut] + P2B + P2B",
            "r_cont": "doc[:cut] + R4B + P2B",
        },
        "win_doc": [0, LWIN - 1],
        "win_cont": [0, LCONT - 1],
    }


def geo_r6(docs):
    return {
        "phrases": {
            "ph1": {"text": " The class will be held at the park.",
                    "ids": list(PHRASE_IDS)},
            "ph2": {"text": " The meeting will be held in the hall.",
                    "ids": list(P2_IDS)},
            "ph3": {"text": P3, "ids": list(P3_IDS),
                    "pick_rule": "первый из P2_CANDS[1:]: 9 токенов, ни общего "
                                 "4-грамма с P и P2, не подстрока holdout-дока"},
        },
        "doses": list(DOSES_R6),
        "win": [0, LWIN - 1],
    }


GEOS = {"r4": geo_r4, "r5": geo_r5, "r6": geo_r6}


def _tensor_sha(conds_ce):
    h = hashlib.sha256()
    for k in sorted(conds_ce):
        h.update(k.encode())
        h.update(np.asarray(conds_ce[k], dtype="float64").tobytes())
    return h.hexdigest()


def dump_store(ph, ce_data, docs, n_new, wall, partial, out_path=None):
    store = {
        "experiment": f"AT8_5f_{ph.upper()}",
        "machine": MACHINES[ph],
        "machine_subrevision": SUBREV,
        "model": MODEL,
        "seed": SEED,
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "tz_sha256": sha256_file(TZ[ph]),
        "docs": {d["name"]: {k: d[k] for k in ("domain", "pin", "pin_idx", "T",
                                                "cut", "D", "sha")} for d in docs},
        "conds_ce": {k: ce_data[k] for k in sorted(ce_data)},
        "geometry": GEOS[ph](docs),
        "input_shas": {"AT8_5c_store": S5C_SHA, "AT8_5d_store": S5D_SHA,
                       "AT8_5e_store": S5E_SHA},
        "n_fwd": len(ce_data),
        "n_fwd_new": n_new,
        "wall_s": round(wall, 1),
        "partial": partial,
    }
    store["tensor_sha256"] = _tensor_sha(store["conds_ce"])
    dump_json_atomic(store, out_path or STORES[ph])
    return store["tensor_sha256"]


# ----------------------------- прогон -----------------------------

def run_phase(ph, m, torch, docs, seqs, order, resume):
    t0 = time.time()
    cfg = dict(machine=MACHINES[ph], machine_subrevision=SUBREV,
               experiment=f"AT8_5f_{ph.upper()}", model=MODEL, seed=SEED,
               revision=SUBREV, device="cpu", tz_sha256=sha256_file(TZ[ph]),
               script_sha=sha256_file(os.path.abspath(__file__)),
               started_at=time.strftime("%Y-%m-%dT%H:%M:%S"), log=LOG_OUT,
               resume=bool(resume))
    tr = init_trackio(cfg, RUN_NAMES[ph])
    status = "crash"
    n_new = 0
    try:
        ce_data = {}
        if resume and os.path.exists(STORES[ph]):
            with open(STORES[ph], encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("partial"):
                ce_data = prev["conds_ce"]
                logline(f"{ph}: resume — {len(ce_data)}/{len(order)} условий "
                        f"из чекпоинта")
        tstage(tr, t0, "load", n_existing=len(ce_data))
        for j, key in enumerate(order):
            if key in ce_data:
                continue
            r = A4.fwd(m, torch, seqs[key], 0, 1, want_logp=False, want_h23=False)
            ce = r["ce"]
            if not all(math.isfinite(x) for x in ce):
                raise SystemExit(f"{ph} {key}: NaN/inf в CE — стоп")
            ce_data[key] = ce
            n_new += 1
            done = (j == len(order) - 1)
            if (j + 1) % CKPT_EVERY == 0 or done:
                dump_store(ph, ce_data, docs, n_new, time.time() - t0,
                           partial=not done)
                logline(f"{ph}: {j + 1}/{len(order)} fwd (новых {n_new})"
                        + ("" if done else " [чекпоинт]"))
        # m2: обязательный финальный dump — на резюме, где все ключи уже в сторе,
        # цикл не делает ни одного dump, и стор застрянет partial=True (не читается)
        dump_store(ph, ce_data, docs, n_new, time.time() - t0, partial=False)
        tstage(tr, t0, "forwards", n_fwd=n_new)
        tstage(tr, t0, "store", n_total=len(ce_data))
        status = "ok"
        logline(f"{ph}: done (новых fwd: {n_new}, wall {time.time() - t0:.1f} s)")
        return 0
    finally:
        finish_trackio(tr, t0, status, n_fwd=n_new)


def check_inputs():
    for p, sha in ((S5C, S5C_SHA), (S5D, S5D_SHA), (S5E, S5E_SHA)):
        if not os.path.exists(p):
            raise SystemExit(f"вход {p} не найден — стоп")
        got = sha256_file(p)
        if got != sha:
            raise SystemExit(f"вход {os.path.basename(p)}: sha {got[:16]} != "
                             f"pinned {sha[:16]} — стоп")
    logline("входы: 5c/5d/5e сторы sha OK (пины)")


def load_holdout_c2(tk):
    """32 holdout, идентичные 5c-стору (C2)."""
    docs, _ = A5C.select_holdout(tk, 8)
    with open(S5C, encoding="utf-8") as f:
        s5c = json.load(f)
    for d in docs:
        ref = s5c["docs"].get(d["name"])
        if ref is None:
            raise SystemExit(f"C2: {d['name']} не в 5c-сторе — стоп")
        for kk in ("T", "cut", "D", "sha", "domain"):
            if ref[kk] != d[kk]:
                raise SystemExit(f"C2: {d['name']}.{kk} != 5c-стор — стоп")
    logline(f"holdout: {len(docs)} доков, идентичны 5c-стору (C2 OK)")
    return docs


def load_model(tk):
    from transformers import AutoModelForCausalLM
    import torch
    for _m in ("fla", "fla.ops", "fla.modules", "fla.modules.l2norm"):
        sys.modules[_m] = None
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()
    return m


def smoke():
    """1 док (wiki_0) на фазу: гейты + механика fwd, /tmp-сторы (TZ: smoke)."""
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL)
    check_inputs()
    docs_all = load_holdout_c2(tk)
    pick = pick_p3(tk, [d["ids"] for d in docs_all])
    if pick != (P3, P3_IDS):
        raise SystemExit(f"P3: выбор {pick} != зафиксированного — стоп")
    logline(f"P3: выбор OK ({P3})")
    docs = [d for d in docs_all if d["name"] == "wiki_0"]
    m = load_model(tk)
    _status_ = "crash"
    try:
        for ph in PHASES:
            seqs, ok = BUILDERS[ph](docs_all)
            order = ORDERS[ph](docs_all)
            sub = [k for k in order if k.startswith("wiki_0|")]
            logline(f"smoke {ph}: {len(seqs)} условий (guards {len(ok)}), "
                    f"fwd на {len(sub)} (wiki_0)")
            ce_data = {}
            for key in sub:
                r = A4.fwd(m, torch, seqs[key], 0, 1,
                           want_logp=False, want_h23=False)
                ce = r["ce"]
                if not all(math.isfinite(x) for x in ce):
                    raise SystemExit(f"smoke {ph} {key}: NaN в CE — стоп")
                ce_data[key] = ce
                logline(f"smoke {ph} {key}: CE len={len(ce)}, "
                        f"mean={float(np.mean(ce[128:])):.4f}")
            out = f"/tmp/at8_5f_{ph}_smoke_store.json"
            dump_store(ph, ce_data, docs, len(sub), time.time() - t0,
                       partial=False, out_path=out)
            logline(f"smoke {ph} → {out}")
        _status = "ok"
        logline(f"AT8_5F_SMOKE_DONE (wall {time.time() - t0:.1f} s)")
        return 0
    finally:
        del m
        with open(LOG_OUT, "a", encoding="utf-8") as f:
            f.write("\n".join(_log_buf) + "\n\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default=None, choices=["r4", "r5", "r6", "all"])
    ap.add_argument("--reanalyze", nargs="?", const="all", default=None,
                    choices=["r4", "r5", "r6", "all"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    global LOG_OUT
    if a.log:
        LOG_OUT = a.log

    if a.reanalyze:
        phs = list(PHASES) if a.reanalyze == "all" else [a.reanalyze]
        rc = 0
        for ph in phs:
            try:
                REANALYZE[ph]()
            except SystemExit as e:
                logline(f"reanalyze {ph}: STOP: {e}")
                rc = 1
        with open(LOG_OUT, "a", encoding="utf-8") as f:
            f.write("\n".join(_log_buf) + "\n\n")
        return rc

    if a.smoke:
        return smoke()

    if not a.phase:
        raise SystemExit("нужен --phase r4|r5|r6|all (или --smoke / --reanalyze)")
    phs = list(PHASES) if a.phase == "all" else [a.phase]
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL)
    check_inputs()
    docs = load_holdout_c2(tk)
    pick = pick_p3(tk, [d["ids"] for d in docs])
    if pick != (P3, P3_IDS):
        raise SystemExit(f"P3: выбор {pick} != зафиксированного — стоп")
    logline(f"P3: выбор OK ({P3})")
    m = load_model(tk)
    try:
        for ph in phs:
            if os.path.exists(STORES[ph]):
                with open(STORES[ph], encoding="utf-8") as f:
                    prev = json.load(f)
                if prev.get("partial"):
                    logline(f"{ph}: стор partial — resume")
                else:
                    logline(f"{ph}: стор завершён — фаза пропускается "
                            f"(не перепускается, правило 10)")
                    continue
            seqs, ok = BUILDERS[ph](docs)
            order = ORDERS[ph](docs)
            if set(order) != set(seqs):
                raise SystemExit(f"{ph}: order != seqs — стоп")
            logline(f"{ph}: {len(seqs)} условий, guards OK: {len(ok)}")
            resume = bool(json.load(open(STORES[ph])).get("partial")) \
                if os.path.exists(STORES[ph]) else False
            rc = run_phase(ph, m, torch, docs, seqs, order, resume)
            if rc != 0:
                return rc
        # self-audit (r1.2): маркер до finally-flush — раньше он шёл только в stdout
        logline(f"AT8_5F_RUN_DONE phases={phs} (total wall {time.time() - t0:.1f} s)")
    finally:
        del m
        with open(LOG_OUT, "a", encoding="utf-8") as f:
            f.write("\n".join(_log_buf) + "\n\n")
    return 0


# ----------------------------- disk-only реанализ -----------------------------

def load_store(path):
    with open(path, encoding="utf-8") as f:
        st = json.load(f)
    if st.get("partial"):
        raise SystemExit(f"{path}: store partial=True — фаза не завершена — стоп")
    h = hashlib.sha256()
    for k in sorted(st["conds_ce"]):
        h.update(k.encode())
        h.update(np.asarray(st["conds_ce"][k], dtype="float64").tobytes())
    if h.hexdigest() != st["tensor_sha256"]:
        raise SystemExit(f"{path}: tensor_sha256 {st['tensor_sha256'][:16]} != "
                         f"пересчёт {h.hexdigest()[:16]} — стоп")
    return st


def load_inputs():
    check_inputs()
    return (json.load(open(S5C, encoding="utf-8")),
            json.load(open(S5D, encoding="utf-8")),
            json.load(open(S5E, encoding="utf-8")))


def s_i_map(s5c, docs):
    """s_i = max(mean(ctrl[ic][8:]), MIN_S), ic по L5D (окно продолжения 5d/5e — одна шкала на все фазы)."""
    l5d = get_l5d()
    out = {}
    for d in docs:
        T, cut = d["T"], d["cut"]
        ctrl = np.asarray(s5c["conds_ce"][f"{d['name']}|ctrl|0"], dtype="float64")
        if ctrl.size != T - 1:
            raise SystemExit(f"{d['name']}: ctrl len {ctrl.size} != {T - 1} — стоп")
        ic = cut + np.arange(l5d) - 1
        if ic.max() >= ctrl.size:
            raise SystemExit(f"{d['name']}: ctrl index вне диапазона — стоп")
        out[d["name"]] = max(float(np.mean(ctrl[ic][8:])), MIN_S)
    return out


def store_docs(st):
    """Доки стора: name — из ключа (внутренний dict без 'name', как в 5c)."""
    docs = [{**st["docs"][n], "name": n} for n in sorted(st["docs"])]
    if len(docs) != 32:
        raise SystemExit(f"стор: {len(docs)} доков != 32 — стоп")
    return docs


def boot_mean_ci(vals, seed):
    return A5.boot_ci(np.asarray(vals, dtype="float64"),
                      np.random.default_rng(seed), B_BOOT)


def reanalyze_r4():
    t0 = time.time()
    st = load_store(STORES["r4"])
    s5c, s5d, s5e = load_inputs()
    art5d = json.load(open(S5D_ART, encoding="utf-8"))
    docs = store_docs(st)
    for d in docs:
        if s5c["docs"][d["name"]]["sha"] != d["sha"]:
            raise SystemExit(f"R4 C2: {d['name']} sha != 5c-стор — стоп")
    si = s_i_map(s5c, docs)
    l5d = get_l5d()
    seam = (8, 23)   # W_seam, как в 5d (TZ_AT8_5f §4, правка v1.1)
    cc, cc5c = st["conds_ce"], s5c["conds_ce"]
    pairs = (("nb1", "nb2"), ("nb2", "nb3"), ("nb3", "nb4"), ("nb4", "nb1"))
    res, per_doc_all, refs = {}, {}, {}
    for n in DOSES_R4:
        L = 9 * n
        per_doc = {}
        for (a, b) in pairs:
            vals = []
            for d in docs:
                name = d["name"]
                ca = np.asarray(cc[f"{name}|{a}|{n}"], dtype="float64")
                cb = np.asarray(cc[f"{name}|{b}|{n}"], dtype="float64")
                if ca.size != d["T"] + L - 1 or cb.size != d["T"] + L - 1:
                    raise SystemExit(f"R4 {name} {a}/{b} n={n}: len != T+{L}−1 — стоп")
                idx = d["cut"] + L + np.arange(l5d) - 1
                w = idx[seam[0]:seam[1] + 1]
                vals.append(float(np.mean(ca[w] - cb[w]) / si[name]))
            per_doc[f"{a}-{b}"] = vals
        vals_open = []
        for d in docs:
            name = d["name"]
            ca = np.asarray(cc5c[f"{name}|text|{n}"], dtype="float64")
            cb = np.asarray(cc5c[f"{name}|textB|{n}"], dtype="float64")
            idx = d["cut"] + L + np.arange(l5d) - 1
            w = idx[seam[0]:seam[1] + 1]
            vals_open.append(float(np.mean(ca[w] - cb[w]) / si[name]))
        nbar_open = float(np.mean(vals_open))
        ci_open = boot_mean_ci(vals_open, SEED + 1)
        se_open = float(np.std(vals_open, ddof=1) / math.sqrt(len(vals_open)))
        # кросс-чек (M4): референс не хардкодом — null[n].n_mean из 5d-артефакта
        # (W_seam, s_i(L5D)); tol 1e-6: обе стороны — детерминированные пересчёты
        # из зафиксированных (sha-пинов) сторов
        ref_open = float(art5d["null"][str(n)]["n_mean"])
        refs[str(n)] = ref_open
        if abs(nbar_open - ref_open) > 1e-6:
            raise SystemExit(f"R4 n={n}: N̄_open {nbar_open:.6f} != 5d null "
                             f"{ref_open:.6f} (>1e-6) — стоп (C2-регрессия)")
        res[str(n)] = {
            "nbar_open": nbar_open,
            "nbar_open_ci95": [ci_open["lo"], ci_open["hi"]],
            "nbar_open_se": se_open,
            "nbar_open_per_doc": vals_open,
            "nbar_int": {},
        }
        per_doc_all[str(n)] = per_doc
        rng = np.random.default_rng(SEED)
        ratio_b = []
        for _ in range(B_BOOT):
            ib = rng.integers(0, len(docs), len(docs))
            num = float(np.mean(np.asarray(per_doc["nb1-nb2"])[ib]))
            den = float(np.mean(np.asarray(vals_open)[ib]))
            if abs(den) > 1e-6:
                ratio_b.append(num / den)
        ratio_b = np.asarray(ratio_b)
        res_int = res[str(n)]["nbar_int"]
        for (a, b) in pairs:
            v = per_doc[f"{a}-{b}"]
            ci = boot_mean_ci(v, SEED + 2)
            res_int[f"{a}-{b}"] = {"macro": float(np.mean(v)),
                                   "ci95": [ci["lo"], ci["hi"]],
                                   "se": float(np.std(v, ddof=1) / math.sqrt(len(v)))}
        res[str(n)]["ratio_12"] = {
            "value": float(res[str(n)]["nbar_int"]["nb1-nb2"]["macro"] / nbar_open),
            "ci95": [float(np.percentile(ratio_b, 2.5)),
                     float(np.percentile(ratio_b, 97.5))],
            "n_ratio_samples": int(len(ratio_b)),
            "denominator_significant": bool(ci_open["lo"] > 0.0
                                            or ci_open["hi"] < 0.0),
            "power": ("ok" if (ci_open["lo"] > 0.0 or ci_open["hi"] < 0.0)
                      else "UNKNOWN(POWER)"),
        }
        # первичная статистика (M3): парный контраст C_int − C_open, per-doc
        c_int = np.asarray(per_doc["nb1-nb2"], dtype="float64")
        c_op = np.asarray(vals_open, dtype="float64")
        diff = c_int - c_op
        ci_delta = boot_mean_ci(diff, SEED)
        res[str(n)]["delta_paired"] = {
            "macro": float(diff.mean()),
            "ci95": [ci_delta["lo"], ci_delta["hi"]],
            "se": float(np.std(diff, ddof=1) / math.sqrt(len(diff))),
            "per_doc": diff.tolist(),
        }
        res[str(n)]["sd_ratio"] = float(np.std(c_int, ddof=1)
                                        / np.std(c_op, ddof=1))
    def _dver(k):
        lo, hi = res[k]["delta_paired"]["ci95"]
        if lo > 0.0:
            return "NOT_CONTRACTED"
        if hi < 0.0:
            return "CONTRACTED"
        return "UNKNOWN_POWER"
    v8, v16 = _dver("8"), _dver("16")
    if v8 == v16:
        verdict = v8
    elif "UNKNOWN_POWER" in (v8, v16):
        verdict = "UNKNOWN_POWER"
    else:
        verdict = "MIXED"
    r8 = res["8"]["ratio_12"]["value"]
    r16 = res["16"]["ratio_12"]["value"]
    claim = {
        "machine": MACHINES["r4"], "machine_subrevision": SUBREV,
        "store_subrevision": "r1",
        "rule": ("r1.1 (ревью R1, M3): первичная — парный контраст "
                 "Δ(n) = mean_d[C_int(n,(nb1-nb2),d) − C_open(n,d)], per-doc bootstrap "
                 "CI95 (B=10000, seed 0). CONTRACTED: Δ<0 на обеих дозах и CI95 "
                 "исключает 0; NOT_CONTRACTED: Δ>0 на обеих дозах и CI95 исключает 0; "
                 "MIXED: знаки конфликтуют; UNKNOWN_POWER: CI95 хотя бы одной дозы "
                 "содержит 0. r(n) = N̄_int/N̄_open — дескриптор, интерпретируем только "
                 "при CI95(N̄_open), исключающем 0 (иначе UNKNOWN(POWER)); "
                 "sd_ratio = sd(C_int)/sd(C_open) — дескриптор. N̄ — W_seam d=8..23, "
                 "/s_i(L5D=d_com+1), 32 доков (TZ_AT8_5f §4–§5, v1.1)"),
        "stores": {"AT8_5f_R4_store": sha256_file(STORES["r4"]),
                   "AT8_5c_store": S5C_SHA},
        "res": res,
        "per_doc": per_doc_all,
        "crosscheck_nbar_open": {**refs, "tol": 1e-6,
                                 "source": ("5d-артефакт null[n].n_mean "
                                            "(results/AT8/AT8_5d_CE_CONTENT.json; "
                                            "W_seam, s_i(L5D)); не хардкод (M4)")},
        "verdict": verdict,
        "descriptors": {
            "note": "N̄_open — открытия соседей (5c); N̄_int — внутренние окна "
                    "T_nb//4; пара (nb1-nb2) = та же, что (text, textB) в 5c",
            "pairs_otherwise": "остальные пары — дескрипторы, не правило",
            "starts_note": ("geometry.starts в сторе устарел (собственный T//4); "
                            "фактический start = T_nb//4 соседа (ключи 'name|nb{off}') "
                            "— m1"),
            "win_note": ("geometry.win в сторе = [0,31] (r1-метаданные); первичное "
                         "окно анализа — W_seam d=8..23 (TZ v1.1 §4, M2) — self-audit"),
        },
        "wall_s": round(time.time() - t0, 1),
    }
    dump_json_atomic(_clean(claim), CLAIMS["r4"])
    logline(f"R4: verdict {verdict} (r8={r8:.3f}, r16={r16:.3f}) → "
            f"{CLAIMS['r4']}")


def reanalyze_r5():
    t0 = time.time()
    st = load_store(STORES["r5"])
    s5c, s5d, s5e = load_inputs()
    docs = store_docs(st)
    for d in docs:
        if s5c["docs"][d["name"]]["sha"] != d["sha"]:
            raise SystemExit(f"R5 C2: {d['name']} sha != 5c-стор — стоп")
    si = s_i_map(s5c, docs)
    cc = st["conds_ce"]
    L = 9 * R5_N
    # C3: p_doc/r_doc — идентичные последовательности 5e (P2|4 из 5d, rand|4 из 5e)
    d_doc, d_ref = [], []
    max_dev = 0.0
    for d in docs:
        name = d["name"]
        cpd = np.asarray(cc[f"{name}|p_doc|{R5_N}"], dtype="float64")
        crd = np.asarray(cc[f"{name}|r_doc|{R5_N}"], dtype="float64")
        p2 = np.asarray(s5d["p2_connds_ce"][f"{name}|P2|{R5_N}"], dtype="float64")
        rnd = np.asarray(s5e["conds_ce"][f"{name}|rand|{R5_N}"], dtype="float64")
        i32 = d["cut"] + L + np.arange(LWIN) - 1
        here = float(np.mean(cpd[i32] - crd[i32]) / si[name])
        ref = float(np.mean(p2[i32] - rnd[i32]) / si[name])
        max_dev = max(max_dev, abs(here - ref))
        d_doc.append(here)
        d_ref.append(ref)
    if max_dev >= C3_TOL_DOC:
        raise SystemExit(f"C3 R5: max per-doc |Δdoc − 5e| = {max_dev:.5f} >= "
                         f"{C3_TOL_DOC} — регрессия — стоп")
    # Δcont: цель = продолжение фразы (36 позиций)
    d_cont = []
    S = []
    for d in docs:
        name = d["name"]
        cpc = np.asarray(cc[f"{name}|p_cont|{R5_N}"], dtype="float64")
        crc = np.asarray(cc[f"{name}|r_cont|{R5_N}"], dtype="float64")
        i36 = d["cut"] + L + np.arange(LCONT) - 1
        d_cont.append(float(np.mean(cpc[i36] - crc[i36]) / si[name]))
        S.append(crc[i36] - cpc[i36])
    S = np.asarray(S, dtype="float64")          # [32, 36]
    ci_doc = boot_mean_ci(d_doc, SEED)
    ci_cont = boot_mean_ci(d_cont, SEED + 1)
    rng = np.random.default_rng(SEED)
    idxb = rng.integers(0, len(docs), (B_BOOT, len(docs)))
    means_b = S[idxb].mean(axis=1)
    prof_mean = S.mean(axis=0)
    ci_lo = np.percentile(means_b, 2.5, axis=0)
    ci_hi = np.percentile(means_b, 97.5, axis=0)
    d_star = int(np.argmax(prof_mean))
    fit = _exp_fit(prof_mean)
    # m3: дискриминирующее условие — хвост (d≥8) не просто «CI содержит 0», а мал
    # относительно пика у шва: CI_hi(d) < 0.5·max S̄
    smax = float(prof_mean.max())
    seam_loc = (d_star <= 2 and smax > 0.0
                and bool(all(ci_lo[i] <= 0.0 <= ci_hi[i] for i in range(8, LCONT)))
                and bool(all(ci_hi[i] < 0.5 * smax for i in range(8, LCONT))))
    if ci_cont["hi"] < 0.0 and ci_doc["lo"] > 0.0:
        mech = "ATTRACTOR"
    elif ci_doc["hi"] < 0.0 and ci_cont["lo"] > 0.0:
        mech = "DRIFT"
    elif (ci_doc["lo"] <= 0.0 <= ci_doc["hi"]
          and ci_cont["lo"] <= 0.0 <= ci_cont["hi"]):
        mech = "NEUTRAL"
    else:
        mech = "MIXED"
    claim = {
        "machine": MACHINES["r5"], "machine_subrevision": SUBREV,
        "store_subrevision": "r1",
        "rule": ("ATTRACTOR: Δcont CI_hi<0 и Δdoc CI_lo>0; DRIFT: Δdoc CI_hi<0 и "
                 "Δcont CI_lo>0; NEUTRAL: оба CI содержат 0; MIXED: иначе. "
                 "Δcont = PHRASE_REPEAT_INDUCTION: CE продолжения фразы после "
                 "фразового блока (индукционная задача; само по себе не подтверждение "
                 "«притяжения»). SEAM_LOCALIZED_PROFILE: d*<=2, max S̄>0, CI95(d) "
                 "содержит 0 для всех d>=8 и CI_hi(d) < 0.5·max S̄ (дискриминатор, m3) "
                 "(TZ_AT8_5g §6, v1.1)"),
        "stores": {"AT8_5f_R5_store": sha256_file(STORES["r5"]),
                   "AT8_5c_store": S5C_SHA, "AT8_5d_store": S5D_SHA,
                   "AT8_5e_store": S5E_SHA},
        "c3_crosscheck": {"max_per_doc_dev": max_dev, "tol": C3_TOL_DOC,
                          "macro_5e_n4": float(np.mean(d_ref)),
                          "macro_here": float(np.mean(d_doc)),
                          "note": "p_doc/r_doc == последовательности 5e (P2|4/rand|4)"},
        "delta_doc": {"macro": ci_doc["mean"], "ci95": [ci_doc["lo"], ci_doc["hi"]],
                      "per_doc": d_doc},
        "delta_cont": {"macro": ci_cont["mean"],
                       "ci95": [ci_cont["lo"], ci_cont["hi"]],
                       "per_doc": d_cont},
        "S_profile": {
            "d": list(range(LCONT)),
            "mean": prof_mean.tolist(),
            "ci_lo": ci_lo.tolist(),
            "ci_hi": ci_hi.tolist(),
            "d_star": d_star,
            "exp_fit": fit,
            "seam_localized_profile": seam_loc,
        },
        "verdict_mechanism": mech,
        "verdict_profile": ("SEAM_LOCALIZED_PROFILE" if seam_loc
                            else "NO_SEAM_PROFILE"),
        "descriptors": {
            "delta_cont_note": ("p_cont = doc[:cut]+P2B+P2B: предсказание фразы после "
                                "ее же копий (индукция); знаки Δcont и Δdoc сравнимы, "
                                "magnitudes — нет (разные цели) — m4"),
        },
        "wall_s": round(time.time() - t0, 1),
    }
    dump_json_atomic(_clean(claim), CLAIMS["r5"])
    logline(f"R5: mech {mech}, profile {claim['verdict_profile']} "
            f"(d*={d_star}, Δdoc={ci_doc['mean']:+.4f}, "
            f"Δcont={ci_cont['mean']:+.4f}) → {CLAIMS['r5']}")


def _exp_fit(y):
    """S̄(d) ≈ A·exp(−d/τ)+c — least squares (TZ_AT8_5g §6).
    m8: status ok / no_convergence; τ=None только с причиной (r2_none_reason/error)."""
    try:
        from scipy.optimize import curve_fit
        d = np.arange(len(y), dtype="float64")
        p0 = [float(y.max() - y.min()), 3.0, float(y.min())]
        popt, _ = curve_fit(lambda x, A, tau, c: A * np.exp(-x / tau) + c,
                            d, y, p0=p0,
                            bounds=([-np.inf, 0.1, -np.inf],
                                    [np.inf, 100.0, np.inf]), maxfev=20000)
        pred = popt[0] * np.exp(-d / popt[1]) + popt[2]
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot > 0:
            r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot
            return {"status": "ok", "A": float(popt[0]), "tau": float(popt[1]),
                    "c": float(popt[2]), "r2": r2,
                    "tau_at_lower_bound": bool(popt[1] <= 0.1 + 1e-9)}
        return {"status": "ok", "A": float(popt[0]), "tau": float(popt[1]),
                "c": float(popt[2]), "r2": None,
                "tau_at_lower_bound": bool(popt[1] <= 0.1 + 1e-9),
                "r2_none_reason": "ss_tot == 0 (профиль константен — R² не определена)"}
    except Exception as e:
        return {"status": "no_convergence", "A": None, "tau": None, "c": None,
                "r2": None, "error": str(e)}


def reanalyze_r6():
    t0 = time.time()
    st = load_store(STORES["r6"])
    s5c, s5d, s5e = load_inputs()
    docs = store_docs(st)
    for d in docs:
        if s5c["docs"][d["name"]]["sha"] != d["sha"]:
            raise SystemExit(f"R6 C2: {d['name']} sha != 5c-стор — стоп")
    si = s_i_map(s5c, docs)
    cc = st["conds_ce"]
    phrases = st["geometry"].get("phrases")
    if not phrases or set(phrases) != {"ph1", "ph2", "ph3"}:
        raise SystemExit("R6: store geometry без 'phrases' (ph1/ph2/ph3) — стоп")

    def rand_ref(n, name):
        src = s5e if n < 16 else s5c
        return np.asarray(src["conds_ce"][f"{name}|rand|{n}"], dtype="float64")

    def text_ref(n, name):
        return np.asarray(s5c["conds_ce"][f"{name}|text|{n}"], dtype="float64")

    # C3: ph2 — идентичные последовательности 5d/5e (все дозы)
    c3 = {}
    for n in DOSES_R6:
        L = 9 * n
        devs = []
        for d in docs:
            name = d["name"]
            cph = np.asarray(cc[f"{name}|ph2|{n}"], dtype="float64")
            rnd = rand_ref(n, name)
            p2 = np.asarray(s5d["p2_connds_ce"][f"{name}|P2|{n}"], dtype="float64")
            i32 = d["cut"] + L + np.arange(LWIN) - 1
            here = float(np.mean(cph[i32] - rnd[i32]) / si[name])
            ref = float(np.mean(p2[i32] - rnd[i32]) / si[name])
            devs.append(abs(here - ref))
        c3[str(n)] = {"max_per_doc_dev": float(max(devs)), "tol": C3_TOL_DOC}
        if max(devs) >= C3_TOL_DOC:
            raise SystemExit(f"C3 R6 n={n}: max per-doc dev {max(devs):.5f} >= "
                             f"{C3_TOL_DOC} — регрессия — стоп")
    res = {}
    for k in ("ph1", "ph2", "ph3"):
        res[k] = {}
        for n in DOSES_R6:
            L = 9 * n
            vr, vt = [], []
            for d in docs:
                name = d["name"]
                cph = np.asarray(cc[f"{name}|{k}|{n}"], dtype="float64")
                if cph.size != d["T"] + L - 1:
                    raise SystemExit(f"R6 {name} {k} n={n}: len != T+{L}−1 — стоп")
                i32 = d["cut"] + L + np.arange(LWIN) - 1
                vr.append(float(np.mean(cph[i32] - rand_ref(n, name)[i32]) / si[name]))
                vt.append(float(np.mean(cph[i32] - text_ref(n, name)[i32]) / si[name]))
            cir = boot_mean_ci(vr, SEED + int(n))
            cit = boot_mean_ci(vt, SEED + 100 + int(n))
            res[k][str(n)] = {
                "macro_r": cir["mean"], "ci95_r": [cir["lo"], cir["hi"]],
                "per_doc_r": vr,
                "macro_t": cit["mean"], "ci95_t": [cit["lo"], cit["hi"]],
            }
    # S(d) по фразе (строка n=2, pre-reg)
    S_profiles = {}
    for k in ("ph1", "ph2", "ph3"):
        L = 18
        S = []
        for d in docs:
            name = d["name"]
            cph = np.asarray(cc[f"{name}|{k}|2"], dtype="float64")
            rnd = rand_ref(2, name)
            i32 = d["cut"] + L + np.arange(LWIN) - 1
            S.append(rnd[i32] - cph[i32])
        S = np.asarray(S, dtype="float64")
        rng = np.random.default_rng(SEED)
        idxb = rng.integers(0, len(docs), (B_BOOT, len(docs)))
        means_b = S[idxb].mean(axis=1)
        prof_mean = S.mean(axis=0)
        ci_lo = np.percentile(means_b, 2.5, axis=0)
        ci_hi = np.percentile(means_b, 97.5, axis=0)
        d_star = int(np.argmax(prof_mean))
        smax = float(prof_mean.max())
        sol = (d_star <= 2 and smax > 0.0
               and bool(all(ci_lo[i] <= 0.0 <= ci_hi[i] for i in range(8, LWIN)))
               and bool(all(ci_hi[i] < 0.5 * smax for i in range(8, LWIN))))
        S_profiles[k] = {
            "d": list(range(LWIN)),
            "mean": prof_mean.tolist(),
            "ci_lo": ci_lo.tolist(),
            "ci_hi": ci_hi.tolist(),
            "d_star": d_star,
            "exp_fit": _exp_fit(prof_mean),
            "seam_localized_profile": sol,
        }
    # PASS (TZ_AT8_5h §7): CI_lo macro_r(n=2) > 0
    passes = {k: bool(res[k]["2"]["ci95_r"][0] > 0.0) for k in ("ph1", "ph2", "ph3")}
    if not passes["ph2"]:
        raise SystemExit("R6: анкор ph2 (P2) не прошёл PASS при n=2 — "
                         "противоречие 5e-факту — стоп")
    n_pass_other = int(passes["ph1"]) + int(passes["ph3"])
    if n_pass_other >= 2:
        verdict = "PHRASE_GENERALIZES"
    elif n_pass_other == 1:
        verdict = "PARTIAL"
    else:
        verdict = "PHRASE_SPECIFIC"
    claim = {
        "machine": MACHINES["r6"], "machine_subrevision": SUBREV,
        "store_subrevision": "r1",
        "rule": ("PASS(k): CI95_lo macro_r(n=2) > 0 (анкор ph2 обязан пройти). "
                 "PHRASE_GENERALIZES: PASS(ph1) и PASS(ph3); PARTIAL: 1 из 2; "
                 "PHRASE_SPECIFIC: 0 из 2. macro_r = (ph−rand)/s_i, окно продолжения "
                 "d=0..31 (своё окно R6; TZ_AT8_5h §7, v1.1)"),
        "stores": {"AT8_5f_R6_store": sha256_file(STORES["r6"]),
                   "AT8_5c_store": S5C_SHA, "AT8_5d_store": S5D_SHA,
                   "AT8_5e_store": S5E_SHA},
        "phrases": st["geometry"]["phrases"],
        "c3_crosscheck": c3,
        "res": res,
        "S_profiles": S_profiles,
        "passes": passes,
        "verdict": verdict,
        "descriptors": {
            "rand_ref": "5e-стор rand|n (n=2,4,8); 5c-стор rand|16",
            "text_ref": "5c-стор text|n (открытие соседа, сравнимость с 5d ΔP2T)",
            "S_profile_dose": "n=2 (пре-зарегистрировано)",
            "store_provenance": ("script_sha256 в сторе — снапшот последнего dump; "
                                 "процесс запущен под a5147df6 (fwd-ветка побайтово "
                                 "идентична во всех версиях — git diff), store_subrevision r1"),
        },
        "wall_s": round(time.time() - t0, 1),
    }
    dump_json_atomic(_clean(claim), CLAIMS["r6"])
    logline(f"R6: verdict {verdict} (passes: "
            f"{', '.join(k for k in passes if passes[k])}) → {CLAIMS['r6']}")


REANALYZE = {"r4": reanalyze_r4, "r5": reanalyze_r5, "r6": reanalyze_r6}


if __name__ == "__main__":
    raise SystemExit(main())
