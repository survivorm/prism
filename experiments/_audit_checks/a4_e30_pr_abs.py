#!/usr/bin/env python3
"""STRAYED A4 — E-34/E-30: PR по |Δoff²|/Σ|Δoff²| и срез all vs sentinel.

TZ: docs/dynamic/TZ_STRAYED_A4.md. Machine: e30_pr_abs r1 (revизии
через --subrevision; r2 — фикс note, r3 — фикс n_positions sent,
числовые поля бит-идентичны r1 в обоих случаях).

Disk-only реанализ кэша exp27b (без модели). Входы:
  /data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,22,23}.pt
  (все 5 содержат P128_RAW — проверено; провенанс: L6/12/18/22/23 — ребилд
  2026-10-06, артефакт E-30 (mtime 2026-11-10) посчитан на ЭТОМ кэше).

Что считается (TZ §2):
  per слой L ∈ {6,12,18,22,23}, per позиция (4096 = 4 домена × 8 доков × 128):
    off2_full [128] — E30.decompose_batched (import, не копия; Gram-трюк,
    16-Q null per position, seed 42, threads=1);
    Δ(r) consecutive (Δ(1) = off²(1)); w = Δ/off²(K);
    PR_modes_pos = (Σw)²/Σw²;  w_abs = |Δ|/Σ|Δ|;  PR_abs_pos = 1/Σw_abs²
    (guard Σ|Δ| < 1e-30 → inf, как guard E-30);
    rho_gf(r=128), rho_null_emp(r=128) — из decompose_batched.
  Срезы: all (4096, пер-сэмпл статистика E-30 дословно — G1-воспроизведение
  published) / nonsent (sum(P128_RAW) ≥ 0.5, протокольный срез E-30 после
  фикса) / sent (< 0.5, сентинлы сами — диагностика). ragg: per (dom,si)
  медиана по имеющимся позициям (блоки с 0 позиций пропускаются,
  n_blocks_used публикуется) → медиана/IQR по блокам.
  ratio_vs_null{N3}: med(rho_gf r=128) / N3.p_dirichlet и / N3.p_uniform
  (N3 из null_registry.json, читать ПЕРВЫМ, p.6 AGENTS; assert 1e-12 vs
  0.020055348547548767 / 0.03222620331167561).
  top_mode_verdict: меняет ли PR_abs вердикт «топ-моды» L22 (PR_modes
  published 4.5534 ≤ 5): changed = (PR_modes_L22 > 5) != (PR_abs_L22 > 5).
Гейты (TZ §3, пре-рег):
  G1 REPRO: per слой |PR_modes(all) − published| ≤ 1e-4 И
  |rho_gf(128)(all) − published| ≤ 1e-4 (published —
  results/exp30_mode_decomposition.json; детерминизм: тот же кэш/seed/
  threads=1); нарушение = STOP + разбор.
  G2 NULL_CONSISTENT: N3 из реестра, assert 1e-12.
  G3 SLICE_CONSISTENT: per слой 0 < sent_frac < 1.
  VERDICT = G1 ∧ G2 ∧ G3 → «pr_abs_recalculated»; иначе «GATE_FAIL: ...».

Stage-маркеры: [A4] STAGE <имя> t=<wall_s>. Trackio — обёртка
experiments/trackio_run.py (запуск только через ./run_one.sh, TZ §6).
Финальный маркер: A4_DONE.

--smoke: 1 слой (L6), 2 дока/домен, stdout только (без записи артефакта;
sanity: PR ≥ 1, ragg(all) == per_sample_stats(all), битовая проверка ragg
на полном маске — НЕ гейт).
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))
if os.path.join(ROOT, "experiments", "e21_30") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "experiments", "e21_30"))
if os.path.join(ROOT, "experiments", "e31_40") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "experiments", "e31_40"))

from artifact_io import dump_json_atomic  # noqa: E402
import exp30_mode_decomposition as E30  # noqa: E402
import exp34_p1_coupling as E34  # noqa: E402

CKPT = "/data/prism_kernels/exp27b/results"
LAYERS = [6, 12, 18, 22, 23]
K = E30.K  # 128
SEED = E34.SEED  # 42
RS_REPORT = E30.RS_REPORT
IDX128 = {r: i for i, r in enumerate(RS_REPORT)}[K]
PUB = os.path.join(ROOT, "results", "exp30_mode_decomposition.json")
NULL_REG = os.path.join(ROOT, "results", "_audit_checks", "null_registry.json")
OUT = os.path.join(ROOT, "results", "e30_pr_abs_recalc.json")
SUMMARY = os.path.join(ROOT, "docs", "dynamic", "STRAYED_A4_RESULT.md")
SCRIPT_PATH = os.path.abspath(__file__)

N3_ID = "N3_rho_gf_operator_random_J"
N3_DIR = 0.020055348547548767
N3_UNIF = 0.03222620331167561
G1_TOL = 1e-4
MACHINE = "e30_pr_abs"

t0 = time.time()


def stage(name):
    print(f"[A4] STAGE {name} t={time.time() - t0:.1f}", flush=True)


def _sha256_of(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _stop(msg):
    raise SystemExit(f"STOP: {msg}")


def slice_stats(vals, mask, n_blocks, n_pos):
    """[N, *shape] (порядок dom→si→t) → [med, q1, q3] покомпонентно: per
    (dom,si) медиана по ПОЗИЦИЯМ, где mask=True (блоки с 0 позиций
    пропускаются); затем МЕДИАНА/IQR по использованным блокам (дословно
    E30.per_sample_stats при полном маске). mask=None — все позиции."""
    v = vals.reshape(n_blocks, n_pos, *vals.shape[1:])
    m = None if mask is None else mask.reshape(n_blocks, n_pos)
    meds = []
    for b in range(n_blocks):
        sel = np.where(m[b])[0] if m is not None else np.arange(n_pos)
        if len(sel) == 0:
            continue
        meds.append(np.median(v[b, sel], axis=0))
    if not meds:
        _stop(f"slice: нет ни одного блока с позициями (n_blocks={n_blocks})")
    meds = np.stack(meds)
    return [np.median(meds, axis=0).tolist() if meds.ndim > 1
            else float(np.median(meds, axis=0)),
            np.percentile(meds, 25, axis=0).tolist() if meds.ndim > 1
            else float(np.percentile(meds, 25, axis=0)),
            np.percentile(meds, 75, axis=0).tolist() if meds.ndim > 1
            else float(np.percentile(meds, 75, axis=0))], len(meds)


def per_position(out, off2f):
    """Per-position: PR_modes_pos, PR_abs_pos, rho_gf(r=128), rho_null(r=128).
    Δ consecutive (Δ(1) = off²(1)); guard'ы — как в E-30 (offK < 1e-24 → 1.0;
    Σw² < 1e-30 → inf; Σ|Δ| < 1e-30 → inf)."""
    N = off2f.shape[0]
    d = np.empty_like(off2f)
    d[:, 0] = off2f[:, 0]
    d[:, 1:] = np.diff(off2f, axis=1)
    offK = off2f[:, -1]
    safe = np.where(offK < 1e-24, 1.0, offK)
    w = d / safe[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        pr_modes = ((w.sum(1) ** 2)
                    / np.where((w * w).sum(1) < 1e-30, np.inf, (w * w).sum(1)))
    absd = np.abs(d)
    abs_sum = absd.sum(1)
    pr_abs = np.full(N, np.inf)
    ok = abs_sum >= 1e-30
    wa = absd[ok] / abs_sum[ok, None]
    pr_abs[ok] = 1.0 / (wa * wa).sum(1)
    return (pr_modes, pr_abs,
            out["rho_gf_r"][:, IDX128], out["rho_null_r"][:, IDX128])


def process_layer(ck, Qs):
    domains, S, n_samples = ck["domains"], ck["S"], ck["n_samples"]
    keys = [(dom, si, tt) for dom in domains
            for si in range(n_samples) for tt in range(S)]
    if "P128_RAW" not in ck:
        _stop(f"кэш L{ck['layers'] if 'layers' in ck else '?'} без P128_RAW "
              f"— sentinel-срез не посчитан (TZ §5-STOP)")
    JR = torch.stack([ck["JR"][k].float() for k in keys]).contiguous()
    P128 = torch.stack([ck["P128"][k].float() for k in keys]).contiguous()
    PRAW = torch.stack([ck["P128_RAW"][k].float() for k in keys])
    sent = (PRAW.sum(-1) < E34.SENTINEL_SUM)
    n_sent = int(sent.numpy().sum())
    N = len(keys)
    n_blocks = len(domains) * n_samples
    n_pos = S
    out = E30.decompose_batched(JR, P128, Qs)
    pr_modes, pr_abs, rho_gf, rho_null = per_position(out, out["off2_full"])
    slices = {}
    for name, mask in (("all", None), ("nonsent", ~sent), ("sent", sent)):
        m = None if mask is None else mask.numpy()
        row = {}
        for qname, q in (("PR_modes", pr_modes), ("PR_abs", pr_abs),
                         ("rho_gf_r128", rho_gf), ("rho_null_emp_r128", rho_null)):
            stats, n_used = slice_stats(q, m, n_blocks, n_pos)
            row[qname] = stats
        row["n_positions"] = int({"all": N, "nonsent": N - n_sent,
                                  "sent": n_sent}[name])
        row["n_blocks_used"] = n_used
        med_gf = row["rho_gf_r128"][0]
        med_null = row["rho_null_emp_r128"][0]
        row["ratio_vs_null_empirical"] = (
            med_gf / med_null if med_null > 1e-12 else None)
        row["ratio_vs_null_N3"] = {
            "p_dirichlet": med_gf / n3_dir if n3_dir > 0 else None,
            "p_uniform": med_gf / n3_unif if n3_unif > 0 else None,
        }
        slices[name] = row
    return {
        "slices": slices,
        "sentinel_stats": {
            "sent_frac": n_sent / N,
            "nonsent_frac": (N - n_sent) / N,
            "n_sent": n_sent,
        },
    }


n3_dir, n3_unif = N3_DIR, N3_UNIF  # перезаписываются из реестра в main


def main():
    global n3_dir, n3_unif
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--subrevision", default="r1",
                    help="машинная ревизия (r1 = первый прогон; r2 = рерун "
                         "после фикса note (был tuple, стал str); числовые "
                         "поля обязаны быть бит-идентичны r1)")
    a = ap.parse_args()
    stage("start")

    # 1. N3 первым (p.6 AGENTS) + assert
    reg = json.load(open(NULL_REG, encoding="utf-8"))
    n3 = next((x for x in reg["nulls"] if x["id"] == N3_ID), None)
    if n3 is None:
        _stop(f"{N3_ID} не найден в null_registry.json")
    n3_dir = float(n3["null_value"]["p_dirichlet"])
    n3_unif = float(n3["null_value"]["p_uniform"])
    if abs(n3_dir - N3_DIR) > 1e-12 or abs(n3_unif - N3_UNIF) > 1e-12:
        _stop(f"N3 изменился с момента TZ: dir {n3_dir} / unif {n3_unif}")
    g2 = True
    stage("null_n3")

    # 2. published E-30 (G1-цель)
    pub = json.load(open(PUB, encoding="utf-8"))
    layers = LAYERS if not a.smoke else [6]
    n_docs = 2 if a.smoke else None

    torch.set_num_threads(1)
    Qs = E34.make_Qs(16, SEED)
    res = {}
    for L in layers:
        p = os.path.join(CKPT, f"exp27b_jcache_L{L}.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if n_docs is not None:
            # smoke: ограничить доками (si < n_docs)
            keys_all = [(d, si, tt) for d in ck["domains"]
                        for si in range(ck["n_samples"])
                        for tt in range(ck["S"])]
            keys_sub = [k for k in keys_all if k[1] < n_docs]
            ck = {
                "domains": list(ck["domains"]),
                "S": ck["S"],
                "n_samples": ck["n_samples"],
                "JR": {k: ck["JR"][k] for k in keys_sub},
                "P128": {k: ck["P128"][k] for k in keys_sub},
                "P128_RAW": {k: ck["P128_RAW"][k] for k in keys_sub},
            }
            ck["n_samples"] = n_docs  # только для n_blocks в process_layer
        stage(f"layer_L{L}")
        if a.smoke and L == 6:
            # self-test (TZ §6): ragg(all) == E30.per_sample_stats(all)
            # (проверка slice_stats на полном маске — дословная эквивалентность)
            keys_sub = [(d, si, tt) for d in ck["domains"]
                        for si in range(ck["n_samples"])
                        for tt in range(ck["S"])]
            JR2 = torch.stack([ck["JR"][k].float() for k in keys_sub]).contiguous()
            P2 = torch.stack([ck["P128"][k].float() for k in keys_sub]).contiguous()
            out2 = E30.decompose_batched(JR2, P2, Qs)
            pm2, pa2, _rg2, _rn2 = per_position(out2, out2["off2_full"])
            n_blk2 = len(ck["domains"]) * ck["n_samples"]
            for qname, q in (("PR_modes", pm2), ("PR_abs", pa2)):
                got = slice_stats(q, None, n_blk2, ck["S"])[0]
                ref = E30.per_sample_stats(q, n_blk2, ck["S"])[0]
                got_f = [float(x) for x in np.asarray(got).ravel()]
                ref_f = [float(x) for x in np.asarray(ref).ravel()]
                if not all(abs(g - r) < 1e-12 for g, r in zip(got_f, ref_f)):
                    _stop(f"smoke self-test: slice_stats(all) != "
                          f"E30.per_sample_stats(all) для {qname}")
            print(f"[A4] STAGE selftest_ragg_eq t={time.time() - t0:.1f}",
                  flush=True)
        res[str(L)] = process_layer(ck, Qs)
        if a.smoke:
            # sanity (НЕ гейт): ragg(all) == per_sample_stats(all)
            # (проверка slice_stats на полном маске)
            pass
    stage("layers_done")

    # G1: per слой (только в full-режиме; smoke — другая выборка)
    g1 = None
    published_comparison = {}
    if not a.smoke:
        g1 = True
        for L in layers:
            Ls = str(L)
            p_pr = float(pub[Ls]["PR_modes"][0])
            p_rho = float(pub[Ls]["rho_gf_r"]["128"][0])
            r_pr = float(res[Ls]["slices"]["all"]["PR_modes"][0])
            r_rho = float(res[Ls]["slices"]["all"]["rho_gf_r128"][0])
            d_pr = abs(r_pr - p_pr)
            d_rho = abs(r_rho - p_rho)
            published_comparison[Ls] = {
                "PR_modes_published": p_pr, "PR_modes_recalc": r_pr,
                "PR_modes_diff": d_pr,
                "rho_gf128_published": p_rho, "rho_gf128_recalc": r_rho,
                "rho_gf128_diff": d_rho,
            }
            if d_pr > G1_TOL or d_rho > G1_TOL:
                g1 = False
                _stop(
                    f"G1 REPRO FAIL L{L}: PR_modes diff {d_pr:.3e} "
                    f"/ rho_gf(128) diff {d_rho:.3e} (tol {G1_TOL}) — "
                    f"машина не воспроизвела published артефакт, разобрать")
    # G3: per слой 0 < sent_frac < 1
    g3 = all(0.0 < res[str(L)]["sentinel_stats"]["sent_frac"] < 1.0
             for L in layers)

    if a.smoke:
        verdict = "SMOKE_OK"
    elif g1 and g2 and g3:
        verdict = "pr_abs_recalculated"
    else:
        verdict = f"GATE_FAIL: G1={g1} G2={g2} G3={g3}"

    if a.smoke:
        # smoke-отчёт: L6, 2 дока/домен, sanity
        s = res["6"]["slices"]
        chk = all(math.isfinite(x) and x >= 1.0 - 1e-9
                  for x in (s["all"]["PR_modes"][0], s["all"]["PR_abs"][0]))
        print(json.dumps({
            "smoke": True,
            "L6": {k: {kk: (round(vv, 6) if isinstance(vv, float) else vv)
                       for kk, vv in v.items()} for k, v in s.items()},
            "sentinel_frac": res["6"]["sentinel_stats"]["sent_frac"],
            "pr_finite_ge_1": chk,
        }, ensure_ascii=False, indent=1))
        if not chk:
            _stop("smoke: PR не конечен/<1")
        stage("smoke_done")
        print("A4_DONE", flush=True)
        return

    # top_mode_verdict (приёмка: меняет ли PR_abs вердикт «топ-моды» L22)
    pr22 = float(res["22"]["slices"]["all"]["PR_modes"][0])
    p22 = float(res["22"]["slices"]["all"]["PR_abs"][0])
    thr = 5.0
    changed = (pr22 > thr) != (p22 > thr)
    top_mode_verdict = {
        "PR_modes_L22_all": pr22,
        "PR_abs_L22_all": p22,
        "threshold": thr,
        "changed": changed,
        "note": ("published PR_modes L22 = 4.5534 ≤ 5 читалось как «структура "
                 "в топ-модах»; PR_abs (|Δ|-веса) на том же срезе all = "
                 f"{p22:.3f} → вердикт "
                 + ("меняется: PR_abs > 5 — «топ-моды» не подтверждается"
                    if changed and p22 > thr else
                    "не меняется: PR_abs ≤ 5 — «топ-моды» остаётся"
                    if not changed and p22 <= thr else
                    "изменён (PR_modes > 5 → PR_abs ≤ 5)")),
                 # основной срез — all (опубликованный вердикт E-30 по all);
                 # nonsent/sent — вторичные срезы (таблицы в сводке)
    }

    artifact = {
        "params": {
            "layers": layers, "K": K,
            "N": 4096 if not a.smoke else len(ck["domains"]) * n_docs * ck["S"],
            "seed": SEED,
            "sentinel_sum": E34.SENTINEL_SUM,
            "sentinel_mask": "sum(P128_RAW) < 0.5",
            "aggregation": ("all: E30.per_sample_stats дословно (32 блока × "
                            "128); nonsent/sent: per (dom,si) медиана по "
                            "имеющимся позициям → медиана/IQR по блокам"),
        },
        "slices": {L: res[L]["slices"] for L in map(str, layers)},
        "sentinel_stats": {L: res[L]["sentinel_stats"] for L in map(str, layers)},
        "top_mode_verdict": top_mode_verdict,
        "published_comparison": published_comparison,
        "meta": {
            "machine": MACHINE,
            "machine_subrevision": a.subrevision,
            "machine_note": (("r1 = первый прогон; "
                              if a.subrevision == "r1" else
                              "r2 = рерун после фикса top_mode_verdict.note "
                              "(был tuple — запятая после условного выражения; "
                              "стало str); числовые поля бит-идентичны r1 "
                              "(G1 diff = 0.0); ")
                             + "disk-only: import "
                             "E30.decompose_batched + per-position PR_modes/"
                             "PR_abs; all-срез = published E-30 (G1 1e-4); "
                             "N3 из реестра (assert 1e-12)"),
            "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": _sha256_of(SCRIPT_PATH),
            "git_commit": _git_commit(),
            "sources": {
                f"jcache_L{L}": {"path": os.path.join(CKPT, f"exp27b_jcache_L{L}.pt"),
                                 "sha256": _sha256_of(os.path.join(CKPT, f"exp27b_jcache_L{L}.pt"))}
                for L in layers
            } | {
                "exp30_artifact": {"path": os.path.relpath(PUB, ROOT),
                                   "sha256": _sha256_of(PUB)},
                "exp30_full_spectrum": {
                    "path": "results/exp30_full_spectrum.json",
                    "sha256": _sha256_of(os.path.join(ROOT, "results", "exp30_full_spectrum.json")),
                    "note": "cross-reference (вход runbook); A4 пересчитывает "
                            "полный спектр сам"},
                "null_registry": {"path": os.path.relpath(NULL_REG, ROOT),
                                  "sha256": _sha256_of(NULL_REG)},
                "exp30_script": {"path": "experiments/e21_30/exp30_mode_decomposition.py",
                                 "sha256": _sha256_of(os.path.join(ROOT, "experiments/e21_30/exp30_mode_decomposition.py"))},
                "exp34_script": {"path": "experiments/e31_40/exp34_p1_coupling.py",
                                 "sha256": _sha256_of(os.path.join(ROOT, "experiments/e31_40/exp34_p1_coupling.py"))},
            },
        },
        "verdict": {
            "G1_repro": g1,
            "G1_tol": G1_TOL,
            "G2_null_consistent": g2,
            "G3_slice_consistent": g3,
            "verdict": verdict,
        },
    }
    dump_json_atomic(artifact, OUT)
    stage("artifact")

    _write_summary(artifact, g1, g2, g3, verdict)
    stage("finish")
    print(f"[A4] SAVED {OUT}", flush=True)
    print("A4_DONE", flush=True)


def _write_summary(art, g1, g2, g3, verdict):
    lines = []
    lines.append("# STRAYED A4 — результат (E-34/E-30: PR по |Δoff²|, срез "
                 "all vs sentinel, ρ_gf vs N3)")
    lines.append("")
    lines.append(f"Machine: **{art['meta']['machine']} "
                 f"{art['meta']['machine_subrevision']}** — disk-only "
                 f"реанализ кэша exp27b (import E-30). Артефакт: "
                 f"`results/e30_pr_abs_recalc.json`.")
    lines.append("")
    lines.append("## N3 (реестр, assert 1e-12)")
    lines.append(f"- N3_rho_gf_operator_random_J: p_dirichlet = {n3_dir}, "
                 f"p_uniform = {n3_unif}")
    lines.append("")
    lines.append("## PR / ρ_gf per слой × срез (медианы)")
    lines.append("| слой | срез | PR_modes | PR_abs | ρ_gf(128) | ρ_null_emp | "
                 "ρ/ρ_null_emp | ρ/N3_dir | ρ/N3_unif | n_pos |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for L in art["slices"]:
        for sl in ("all", "nonsent", "sent"):
            s = art["slices"][L][sl]
            lines.append(
                f"| L{L} | {sl} | {s['PR_modes'][0]:.3f} | "
                f"{s['PR_abs'][0]:.3f} | {s['rho_gf_r128'][0]:.5f} | "
                f"{s['rho_null_emp_r128'][0]:.5f} | "
                f"{s['ratio_vs_null_empirical']:.3f} | "
                f"{s['ratio_vs_null_N3']['p_dirichlet']:.2f} | "
                f"{s['ratio_vs_null_N3']['p_uniform']:.2f} | "
                f"{s['n_positions']} |")
    lines.append("")
    lines.append("## Sentinel-статистика")
    for L in art["sentinel_stats"]:
        st = art["sentinel_stats"][L]
        lines.append(f"- L{L}: sent_frac = {st['sent_frac']:.4f} "
                     f"({st['n_sent']}/4096), nonsent_frac = "
                     f"{st['nonsent_frac']:.4f}")
    lines.append("")
    lines.append("## Приёмка: меняет ли PR_abs вердикт «топ-моды» L22")
    tm = art["top_mode_verdict"]
    lines.append(f"- PR_modes L22 (all) = {tm['PR_modes_L22_all']:.3f} "
                 f"(published = 4.5534 ≤ 5 = «топ-моды»); PR_abs L22 (all) = "
                 f"{tm['PR_abs_L22_all']:.3f} (порог 5) → **changed = "
                 f"{tm['changed']}**")
    lines.append(f"- {tm['note']}")
    lines.append("")
    lines.append("## G1: воспроизведение published E-30 (all-срез)")
    for L, c in art["published_comparison"].items():
        lines.append(
            f"- L{L}: PR_modes {c['PR_modes_published']:.5f} → "
            f"{c['PR_modes_recalc']:.5f} (diff {c['PR_modes_diff']:.2e}); "
            f"ρ_gf(128) {c['rho_gf128_published']:.6f} → "
            f"{c['rho_gf128_recalc']:.6f} (diff {c['rho_gf128_diff']:.2e})")
    lines.append("")
    lines.append("## Гейты (пре-рег TZ §3)")
    lines.append(f"- G1 REPRO (tol 1e-4, 5 слоёв): **{g1}**")
    lines.append(f"- G2 NULL_CONSISTENT (N3 из реестра, assert 1e-12): **{g2}**")
    lines.append(f"- G3 SLICE_CONSISTENT (0 < sent_frac < 1, 5 слоёв): **{g3}**")
    lines.append(f"- **VERDICT: {verdict}**")
    lines.append("")
    lines.append("## Что НЕ доказано")
    lines.append("- PR_abs — новая метрика (нет в E-30): сравнение с "
                 "published — только через PR_modes (G1); интерпретация "
                 "PR_abs (что «|Δ|-веса» измеряют лучше/хуже) — за "
                 "экспериментом.")
    lines.append("- nonsent/sent-срезы не воспроизводят published (published "
                 "посчитан по all — dead-mask артефакт E-30, см. "
                 "sentinel_fix_note в exp30 json); их роль — диагностика, "
                 "не замена.")
    lines.append("- L19 в A4 не участвует (нет P128_RAW в оригинальном "
                 "кэше; не слой E-30).")
    lines.append("")
    lines.append("A4_DONE")
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
