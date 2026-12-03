#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5e (R3): size-null на всех дозах — rand(n) для n ∈ {2,4,8} (96 fwd).

ТЗ: docs/TZ_AT8_5e.md (v1.0). Машина: at8_5e-r1. Источник:
docs/dynamic/AT8_5d_RECOMMENDATIONS.md §9 R3 (чистейшая фальсификация D4).

Режимы:
  (нет арг)   полный прогон: holdout (== 5c) → 96 форвардов → стор
  --smoke     2 дока × 3 дозы = 6 форвардов, /tmp-стор, ничего в results/
  --reanalyze --store <store.json>  disk-only статистика (R3-вердикт)

Блок: RND[:9n] — префикс той же случайной строки RND (AT8_3, sha 0dae5659…);
с ростом n меняется только размер блока. Контрасты: (P2−rand), (rand−text),
(shuf−rand) — W_seam, s_i — как в 5c/5d.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))

import AT8_3 as A3             # RND, RND_SHA  # noqa: E402
import AT8_4 as A4             # fwd  # noqa: E402
import AT8_5 as A5             # sign_test, boot_ci  # noqa: E402
import AT8_5c as A5C           # select_holdout, T_MIN/T_MAX, logline-утилиты  # noqa: E402

MACHINE = "at8_5e-r1"
SUBREV = "r1"
MODEL = "/data/Qwen/Qwen3.5-0.8B"
TZ_PATH = os.path.join(ROOT, "docs", "TZ_AT8_5e.md")
S5C = os.path.join(ROOT, "results", "AT8", "AT8_5c_store.json")
S5D = os.path.join(ROOT, "results", "AT8", "AT8_5d_store.json")
STORE_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5e_store.json")
ART_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5e_SIZE_NULL.json")
LOG_OUT = os.path.join(ROOT, "logs", "AT8", "AT8_5e_run.log")
RUN_NAME = "expAT8_5e_randdose_r1"

DOSES = (2, 4, 8)              # новые условия (16 — уже в 5c-сторе)
N_PER_DOM = 8
N_BOOT = 10000
SEED = 0
SEAM = (8, 23)
MIN_S = 0.05
SPEC_FLOOR = 0.05     # |N̄| ниже этого — уровень шума нуля; specificity не публикуется
COST_STOP_MEDIAN = 10
COST_STOP_LA = 8.0
COST_STOP_AVAIL = 12.0
COST_PRIOR_S = 8.6             # смета 5c, с/фд
COST_STOP_S = 2 * COST_PRIOR_S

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


def dump_json_atomic(obj, path):
    sys.path.insert(0, ROOT)
    from tools.artifact_io import dump_json_atomic as dja
    dja(obj, path)


def init_trackio(cfg):
    try:
        import trackio
    except Exception as e:
        logline(f"trackio: недоступен ({e}) — прогон без тайм-меток")
        return None
    try:
        tr = trackio.init(project="prism", name=RUN_NAME, config=cfg)
        logline(f"trackio: {RUN_NAME}")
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


def _box_state():
    try:
        la15 = float(open("/proc/loadavg").read().split()[1])  # shortcut: 5-мин, как 5d
        with open("/proc/meminfo") as f:
            avail_g = int(f.read().split("MemAvailable:")[1].split()[0]) / 1048576
        return la15, avail_g
    except Exception:
        return None


# ---------------------------------------------------------------- стимулы

def build_seqs(docs):
    """{name: {n: seq}} — rand(n) = RND[:9n]; guards (C2) как в 5c."""
    assert A3.RND_SHA and hashlib.sha256(
        json.dumps(A3.RND).encode()).hexdigest() == A3.RND_SHA, "S4: sha RND != TZ"
    seqs, ok = {}, []
    for doc in docs:
        T, cut = doc["T"], doc["cut"]
        for n in DOSES:
            Ln = 9 * n
            blk = list(A3.RND[:Ln])
            if len(blk) != Ln:
                raise SystemExit(f"{doc['name']} n={n}: RND[:{Ln}] != {Ln} — стоп")
            seq = list(doc["ids"][:cut]) + blk + list(doc["ids"][cut:])
            if len(seq) != T + Ln:
                raise SystemExit(f"{doc['name']} n={n}: len {len(seq)} != T+{Ln} (C2)")
            if seq[cut + Ln:] != list(doc["ids"][cut:]):
                raise SystemExit(f"{doc['name']} n={n}: суффикс != ids[cut:] (C2)")
            seqs[(doc["name"], n)] = seq
            ok.append(f"{doc['name']} n={n}: len+суффикс OK")
    return seqs, ok


def run_forwards(m, torch, docs, seqs, full=True):
    """96 fwd (32×3): n=2 → n=4 → n=8; cost-stop как в 5d."""
    ce_data, fw_times, n_fwd = {}, [], 0
    total = len(seqs) if full else 6
    order = [(d["name"], n) for n in DOSES for d in docs]
    for j, (name, n) in enumerate(order):
        if not full and j >= 6:
            break
        doc = next(d for d in docs if d["name"] == name)
        seq = seqs[(name, n)]
        Ln = 9 * n
        t0 = time.time()
        r = A4.fwd(m, torch, seq, doc["cut"] + Ln,
                   min(doc["D"] + 1, len(seq) - doc["cut"] - Ln),
                   want_logp=False, want_h23=False)
        ce = r["ce"]
        if not all(np.isfinite(x) for x in ce):
            raise SystemExit(f"{name} rand n={n}: NaN/inf в CE — стоп")
        ce_data[(name, n)] = ce
        n_fwd += 1
        fw_times.append(time.time() - t0)
        if full and len(fw_times) >= COST_STOP_MEDIAN:
            box = _box_state()
            if box is None:
                logline("cost-stop: состояние бокса не прочитано — проверка пропущена")
            elif box[0] >= COST_STOP_LA or box[1] < COST_STOP_AVAIL:
                logline(f"cost-stop: LA15={box[0]:.2f}, avail={box[1]:.0f}G — замер "
                        f"недействителен; прогон продолжается")
            else:
                rate = float(np.median(fw_times[-COST_STOP_MEDIAN:]))
                est_rest = rate * (total - n_fwd)
                if est_rest > COST_STOP_S:
                    raise SystemExit(
                        f"cost-stop: медиана-{COST_STOP_MEDIAN} = {rate:.1f} с/фд → "
                        f"остаток ≈ {est_rest / 3600:.2f} ч > 2× сметы — стоп (ТЗ §2)")
                logline(f"cost-stop: {n_fwd}/{total} фд, медиана = {rate:.1f} с/фд")
        if n_fwd % 16 == 0 or (not full):
            logline(f"forwards: {n_fwd}/{total} ({name} rand n={n})")
    return ce_data, n_fwd


# ---------------------------------------------------------------- стор

def store_from_ce(ce_data, s5c_docs, n_fwd):
    out = dict(
        experiment="T8.3f", machine=MACHINE, machine_subrevision=SUBREV,
        model=MODEL, seed=SEED,
        script_sha256=sha256_file(os.path.abspath(__file__)),
        tz_sha256=sha256_file(TZ_PATH),
        doses=list(DOSES),
        rnd_sha=A3.RND_SHA,
        block_rule="blk_rand(n) = RND[:9n] — префикс одной случайной строки (ТЗ §1)",
        n_fwd=n_fwd,
        docs={k: {kk: v[kk] for kk in ("domain", "T", "cut", "D", "sha")}
              for k, v in s5c_docs.items()},
        conds_ce={f"{name}|rand|{n}": ce for (name, n), ce in ce_data.items()},
        input_shas=dict(s5c=sha256_file(S5C), s5d=sha256_file(S5D)),
        wall_s=None,
    )
    # tensor_sha256 — как в 5c (sorted keys + float64-байты)
    h = hashlib.sha256()
    for k in sorted(out["conds_ce"]):
        h.update(np.asarray(out["conds_ce"][k], dtype="float64").tobytes())
    out["tensor_sha256"] = h.hexdigest()
    return out


# ---------------------------------------------------------------- реанализ

def reanalyze(store_path, art_out):
    t0 = time.time()
    with open(store_path, encoding="utf-8") as f:
        s5e = json.load(f)
    with open(S5C, encoding="utf-8") as f:
        s5c = json.load(f)
    with open(S5D, encoding="utf-8") as f:
        s5d = json.load(f)
    assert sha256_file(S5C).startswith("6d207fca"), "5c-стор != pinned"
    assert sha256_file(S5D).startswith("fde91c71"), "5d-стор изменился"
    docs = s5c["docs"]
    cc5c, cc5d, cc5e = s5c["conds_ce"], s5d["p2_connds_ce"], s5e["conds_ce"]
    names = sorted(docs)
    L = min(d["D"] for d in docs.values())
    DOSES_ALL = (2, 4, 8, 16)
    sI, geo = {}, {}
    for name in names:
        T, cut = docs[name]["T"], docs[name]["cut"]
        ctrl = np.asarray(cc5c[f"{name}|ctrl|0"], dtype="float64")
        ic = cut + np.arange(L) - 1
        sI[name] = max(float(np.mean(ctrl[ic][8:])), MIN_S)
        geo[name] = dict(T=T, cut=cut, D=int(docs[name]["D"]),
                         domain=docs[name]["domain"], sha=docs[name]["sha"])

    def contrast(a_store, a_tag, b_store, b_tag, n):
        """(a−b)/s_i per-doc, W_seam means; idx по блоку 9n (как 5d)."""
        rows = []
        for name in names:
            _T, cut = docs[name]["T"], docs[name]["cut"]
            xa = np.asarray(a_store[f"{name}|{a_tag}|{n}"], dtype="float64")
            xb = np.asarray(b_store[f"{name}|{b_tag}|{n}"], dtype="float64")
            idx = cut + 9 * n + np.arange(L) - 1
            rows.append(((xa[idx] - xb[idx]) / sI[name])[SEAM[0]:SEAM[1] + 1].mean())
        return np.asarray(rows, dtype="float64")

    # null (text−textB) per-dose W_seam means → N̄ и θ (как 5d: flip-null p95, B=2000)
    nN = {}
    for n in DOSES_ALL:
        nN[n] = contrast(cc5c, "text", cc5c, "textB", n)
    out = dict(
        machine=MACHINE, machine_subrevision=SUBREV,
        rule=("R3-вердикт по (P2−rand)_n (ТЗ §3): per dose SIZE_ARTIFACT (CI95 "
              "содержит 0) / CONTENT (CI_hi<0) / MIXED; общий CONTENT_REAL 4/4, "
              "SIZE_ARTIFACT 4/4, иначе MIXED. B=10000 seed 0. rand — не контроль "
              "когерентности (RECOMMENDATIONS §10)."),
        stores=dict(s5e=sha256_file(store_path), s5c="6d207fca…", s5d="fde91c71…"),
        doses={}, verdict=None, wall_s=None,
    )
    rng = np.random.default_rng(SEED)
    for n in DOSES_ALL:
        dpr = contrast(cc5d, "P2", cc5e if n != 16 else cc5c, "rand", n)
        drt = contrast(cc5e if n != 16 else cc5c, "rand", cc5c, "text", n)
        dsr = contrast(cc5c, "shuf", cc5e if n != 16 else cc5c, "rand", n)
        rec = {}
        for label, v in (("P2_minus_rand", dpr), ("rand_minus_text", drt),
                         ("shuf_minus_rand", dsr)):
            macro = float(v.mean())
            macro_w5 = float(np.clip(v, *np.percentile(v, [5, 95])).mean())
            ci = A5.boot_ci(v, rng, N_BOOT)
            st = A5.sign_test(v)
            rec[label] = dict(
                macro=round(macro, 4), macro_w5=round(macro_w5, 4),
                median=round(float(np.median(v)), 4),
                ci_lo=round(ci["lo"], 4), ci_hi=round(ci["hi"], 4),
                k_pos=int(st["k"]), p=round(float(st["p"]), 4),
                # p без округления: при k=3 двусторонний p = 1.9e-6 и round(...,4) даёт 0.0
                p_exact=float(st["p"]),
                pd=[round(float(x), 4) for x in v])
        r = rec["P2_minus_rand"]
        if r["ci_lo"] <= 0.0 <= r["ci_hi"]:
            dose_verd = "SIZE_ARTIFACT"
        elif r["ci_hi"] < 0:
            dose_verd = "CONTENT"
        else:
            dose_verd = "MIXED"
        # null + specificity (N̄ = null n_mean, как в 5d/RECOMMENDATIONS §5)
        nd = nN[n]
        th_rob = float(A5.flip_null_p95(
            np.clip(nd, *np.percentile(nd, [5, 95])), n_perm=2000, seed=SEED))
        out["doses"][str(n)] = dict(
            **rec,
            nbar=round(float(nd.mean()), 4),
            theta_robust=round(th_rob, 4),
            # специфичность |macro|/|N̄| имеет смысл только когда нуль не на уровне шума
            specificity_P2rand=(round(abs(r["macro"]) / abs(float(nd.mean())), 3)
                                if abs(float(nd.mean())) >= SPEC_FLOOR else None),
            nbar_abs_floor=SPEC_FLOOR,
            verdict=dose_verd,
            source=("5e-store" if n != 16 else "5c-store rand16"),
        )
    k = [out["doses"][str(n)]["verdict"] for n in DOSES_ALL]
    if all(v == "CONTENT" for v in k):
        out["verdict"] = "CONTENT_REAL"
    elif all(v == "SIZE_ARTIFACT" for v in k):
        out["verdict"] = "SIZE_ARTIFACT"
    else:
        out["verdict"] = "MIXED"
    out["verdict_detail"] = {str(n): out["doses"][str(n)]["verdict"] for n in DOSES_ALL}
    # ---- дескрипторы (НЕ правило; вердикт считается выше и не меняется). Внесены после
    # внешнего ревью docs/dynamic/AT8_5e_REVIEW_R1.md (M1: семантика контраста; M2: доза-ответ).
    from scipy import stats as _st
    _ns = np.asarray(DOSES_ALL, dtype="float64")
    _macros = np.asarray([out["doses"][str(n)]["P2_minus_rand"]["macro"] for n in DOSES_ALL])
    _nz = [(n, out["doses"][str(n)]["P2_minus_rand"]) for n in DOSES_ALL
           if not (out["doses"][str(n)]["P2_minus_rand"]["ci_lo"] <= 0.0
                   <= out["doses"][str(n)]["P2_minus_rand"]["ci_hi"])]
    out["descriptors"] = dict(
        descriptors_version=("d2 — 2026-12-02: M1/M2 (d1) + m3 (null дозо-зависим); "
                             "AT8_5e_REVIEW_R1; правило вердикта не менялось"),
        contrast_semantics=("(P2−rand)_n = периодический повтор 9-токеновой фразы n раз "
                            "vs RND[:9n] при равном размере блока; это НЕ контраст "
                            "«связный текст vs шум» (фраза периодична при любом n)"),
        size_matched=True,
        dose_response=dict(n=list(DOSES_ALL), macro=[round(float(m), 4) for m in _macros],
                           spearman_rho=float(_st.spearmanr(_ns, _macros).statistic)),
        only_nonzero_ci_cells=[dict(n=int(n), macro=v["macro"], ci_lo=v["ci_lo"],
                                    ci_hi=v["ci_hi"], sign=("positive" if v["macro"] > 0 else "negative"))
                               for n, v in _nz],
        cross_store_cell="n16: rand из 5c-стора, P2 из 5d-стора",
        run_wall_s=s5e.get("wall_s"),
        # m3: null (N̄ = text−textB) дозо-зависим; в n16 — по величине сравним с эффектом
        null_dose_dependent=(
            "N̄ = " + "/".join(f"{out['doses'][str(n)]['nbar']:+.4f}" for n in DOSES_ALL)
            + " (по n=2/4/8/16) — null дозо-зависим, в n16 по величине сравним с "
            "эффектом (самый шумный); specificity/theta_robust интерпретировать с этим "
            "учётом (AT8_5e_REVIEW_R1 m3)"),
    )
    out["wall_s"] = round(time.time() - t0, 1)
    dump_json_atomic(out, art_out)
    logline(f"R3-артефакт → {art_out}")
    logline(f"VERDICT R3: {out['verdict']} ({out['verdict_detail']})")
    logline(f"wall {out['wall_s']} s")
    return 0


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reanalyze", action="store_true")
    ap.add_argument("--store", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--no-trackio", action="store_true")
    a = ap.parse_args(argv)
    global LOG_OUT
    if a.log:
        LOG_OUT = a.log
    if a.reanalyze:
        return reanalyze(a.store or STORE_OUT, a.out or ART_OUT)
    t0 = time.time()
    cfg = dict(machine=MACHINE, machine_subrevision=SUBREV, experiment="T8.3f",
               model=MODEL, seed=SEED, revision=SUBREV, device="cpu",
               tz_sha256=sha256_file(TZ_PATH),
               script_sha=sha256_file(os.path.abspath(__file__)),
               started_at=time.strftime("%Y-%m-%dT%H:%M:%S"), log=LOG_OUT)
    tr = None if a.no_trackio else init_trackio(cfg)
    status = "crash"
    n_fwd = 0
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        for _m in ("fla", "fla.ops", "fla.modules", "fla.modules.l2norm"):
            sys.modules[_m] = None
        torch.set_grad_enabled(False)
        torch.set_num_threads(6)
        tk = AutoTokenizer.from_pretrained(MODEL)
        n_per_dom = 2 if a.smoke else N_PER_DOM
        docs, _ = A5C.select_holdout(tk, n_per_dom)
        if a.smoke:
            docs = [d for d in docs if d["domain"] == "wiki"][:2]
        # C2: идентичность 5c-стору
        with open(S5C, encoding="utf-8") as f:
            s5c = json.load(f)
        s5c_docs = s5c["docs"]
        for d in docs:
            ref = s5c_docs.get(d["name"])
            assert ref is not None, f"C2: {d['name']} не в 5c-сторе — стоп"
            for kk in ("T", "cut", "D", "sha", "domain"):
                assert ref[kk] == d[kk], f"C2: {d['name']}.{kk} != 5c-стор — стоп"
        logline(f"holdout: {len(docs)} доков, идентичны 5c-стору (C2 OK)")
        tstage(tr, t0, "holdout", n_docs=len(docs))
        seqs, ok = build_seqs(docs)
        logline(f"стимулы: {len(seqs)} условий, guards OK: {len(ok)}")
        tstage(tr, t0, "stimuli", n_seqs=len(seqs))
        m = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()
        ce_data, n_fwd = run_forwards(m, torch, docs, seqs, full=not a.smoke)
        del m
        tstage(tr, t0, "forwards", n_fwd=n_fwd)
        store = store_from_ce(ce_data, {d["name"]: d for d in docs}, n_fwd)
        store["wall_s"] = round(time.time() - t0, 1)
        out_store = "/tmp/at8_5e_smoke_store.json" if a.smoke else STORE_OUT
        dump_json_atomic(store, out_store)
        logline(f"store → {out_store} (sha {sha256_file(out_store)[:16]}, "
                f"tensor {store['tensor_sha256'][:16]}, n_fwd={n_fwd})")
        tstage(tr, t0, "store")
        status = "ok"
        return 0
    finally:
        finish_trackio(tr, t0, status, n_fwd=n_fwd)
        with open(LOG_OUT, "a", encoding="utf-8") as f:
            f.write("\n".join(_log_buf) + "\n\n")


if __name__ == "__main__":
    raise SystemExit(main())
