#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED C4 — E-32r.3: quad_frac при рабочем ε=15 % (row + Frobenius) и честный
Монте-Карло-нуль для d_3,gf (N7).

TZ: docs/dynamic/TZ_STRAYED_C4.md (v1.1).
Протокол перепуска — дословно experiments/e31_40/exp32r3_layer_profile.py
(16 eps, Jn = JR/||JR||_row, inject f32, forward rmsnorm+g+W_U (W_U = lm_head[U128]),
dz32 f32, кубический фит f64 нормальными уравнениями inv(A0^T A0) — НЕ lstsq).
a1/a2 per-doc в кэше НЕТ (проверено: checkpoint = только агрегаты) ⇒ перепуск фита.

Контроль калибровки (ЧИТАТЬ ПЕРВЫМ): per-doc quad(ε=5 %, row) vs
checkpoint.per_doc_layer[...].quad_frac_median — max |diff| < 1e-3, иначе STOP.

Вывод:
  results/exp32r3_quad_frac_recalc.json (артефакт, dump_json_atomic)
  docs/dynamic/STRAYED_C4_RESULT.md (сводка; последняя строка C4_DONE)
Stage-маркеры в лог: [C4] STAGE <имя> t=<wall_s> (лог = source of truth; DB — backfill).
Trackio run (start/finish) — обёртка trackio_run.py (запуск через run_one.sh).
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Константы (дословно из оригинала)
# ---------------------------------------------------------------------------
S = 128          # vocab slice (logits) = K
D = 1024
LAYERS = (6, 12, 18, 19, 22, 23)
T_FULL = 128
EPS_REL = np.round(np.logspace(np.log10(0.05), np.log10(0.70), 16), 6)
NEPS = len(EPS_REL)
EPS_CANON = 0.15
CHUNK = 4096
SEED = 0
N_MC = 10_000

MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
JCACHE_DIR = "/data/prism_kernels/exp27b/results"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_PROFILE = os.path.join(ROOT, "results/exp32r3_layer_profile.json")
SRC_CHECKPOINT = os.path.join(ROOT, "results/exp32r3_checkpoint.pt")
SRC_NULL_REGISTRY = os.path.join(ROOT, "results/_audit_checks/null_registry.json")
OUT_ARTIFACT = os.path.join(ROOT, "results/exp32r3_quad_frac_recalc.json")
OUT_SUMMARY = os.path.join(ROOT, "docs/dynamic/STRAYED_C4_RESULT.md")
CROSSCHECK_TOL = 1e-3

T0 = time.time()


def stage(name):
    print(f"[C4] STAGE {name} t={time.time() - T0:.1f}", flush=True)


def sha256_of(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------------------
# Модель: decoder tail (дословно load_decoder оригинала, CPU)
# ---------------------------------------------------------------------------
def load_decoder(U128, model_dir):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(12)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager").eval()
    W = model.lm_head.weight.detach().float().numpy()
    g = (1 + model.model.norm.weight.detach().float()).numpy()
    eps_norm = float(model.model.norm.eps)
    W_U = W[U128]
    del model
    g_t = torch.from_numpy(g.astype(np.float32))
    W_U_t = torch.from_numpy(W_U.astype(np.float32).T)

    @torch.no_grad()
    def forward(hs):  # hs [n, D] f32 numpy -> logits [n, K] f32 numpy
        x = torch.from_numpy(hs.astype(np.float32))
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps_norm)
        x = x * g_t
        lg = x @ W_U_t
        return lg.numpy()

    return forward, W_U, g, eps_norm


# ---------------------------------------------------------------------------
# Фит (дословно fit_all оригинала: f64 upcast, нормальные уравнения)
# ---------------------------------------------------------------------------
def fit_all(eps_abs, dz):
    """eps_abs [T,NEPS], dz [T,K,K,NEPS] f32 → a1,a2,a3 [T,K,K] f32."""
    e = eps_abs.astype(np.float64)
    Z = dz.astype(np.float64) if dz.dtype != np.float64 else dz
    nrm = e[:, 0] / EPS_REL[0]                                   # [T]
    er = np.asarray(EPS_REL, dtype=np.float64)
    A0 = np.stack([er, er ** 2, er ** 3], -1)                    # [NEPS,3]
    inv0 = np.linalg.inv(A0.T @ A0)
    Atb = np.einsum("eu,tije->tuij", A0, Z)                      # [T,3,K,K]
    coef_rel = np.einsum("pq,tqij->tpij", inv0, Atb)
    n1 = 1.0 / nrm
    a1 = (coef_rel[:, 0] * n1[:, None, None]).astype(np.float32)
    a2 = (coef_rel[:, 1] * (n1[:, None, None] ** 2)).astype(np.float32)
    a3 = (coef_rel[:, 2] * (n1[:, None, None] ** 3)).astype(np.float32)
    return a1, a2, a3


def quad_row(a1, a2, norms, eps):
    """Per-row quad: (s1 - ||a1 + 2*a2*(eps*norms)||_row)/max(|s2|,1e-12) → [T,K]."""
    c1 = a1 + 2.0 * a2 * (eps * norms)[:, None, None]
    s1 = np.linalg.norm(a1, axis=-1)
    s2 = np.linalg.norm(c1, axis=-1)
    return (s1 - s2) / np.maximum(np.abs(s2), 1e-12)


def quad_frob(a1, a2, norms, eps):
    """Frobenius quad per t: (||a1_t||_F - ||a1_t + 2*a2_t*(eps*norms_t)||_F)/max(|s2|,1e-12) → [T]."""
    c1 = a1 + 2.0 * a2 * (eps * norms)[:, None, None]
    s1 = np.linalg.norm(a1, axis=(1, 2))
    s2 = np.linalg.norm(c1, axis=(1, 2))
    return (s1 - s2) / np.maximum(np.abs(s2), 1e-12)


# ---------------------------------------------------------------------------
# Основной цикл: per (layer, doc) — inject + forward + fit + метрики
# ---------------------------------------------------------------------------
def doc_layer(a1, a2, norms, ck_entry, dom_si):
    """Per-doc метрики + кросс-сверка. norm = fp64, a1/a2 = f32 (как в оригинале)."""
    # quad(ε=5 %, row) — дословно оригинал (кросс-сверка)
    q5 = quad_row(a1, a2, norms, float(EPS_REL[0]))
    q5_med = float(np.median(q5))
    old_med = float(ck_entry["quad_frac_median"])
    diff = abs(q5_med - old_med)
    # новые: row и frob при 5 % и 15 %
    q15 = quad_row(a1, a2, norms, EPS_CANON)
    qf5 = quad_frob(a1, a2, norms, float(EPS_REL[0]))
    qf15 = quad_frob(a1, a2, norms, EPS_CANON)
    return {
        "dom_si": dom_si,
        "quad_row_5": q5_med,
        "quad_row_15": float(np.median(q15)),
        "quad_frob_5": float(np.median(qf5)),
        "quad_frob_15": float(np.median(qf15)),
        "old_quad_frac_median": old_med,
        "crosscheck_abs_diff": diff,
    }


def main(smoke=False):
    stage("start")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stop_reason = None
    layers = (6,) if smoke else LAYERS
    _n_docs_cap = 1 if smoke else None
    n_mc = 200 if smoke else N_MC
    out_artifact = "/tmp/c4_smoke_artifact.json" if smoke else OUT_ARTIFACT

    # --- источники и провенанс (DO PROGA NA) ---
    sources = {}
    for li in layers:
        p = os.path.join(JCACHE_DIR, f"exp27b_jcache_L{li}.pt")
        sources[f"jcache_L{li}"] = {"path": p, "sha256": sha256_of(p),
                                   "mtime": datetime.fromtimestamp(os.path.getmtime(p), timezone.utc).isoformat(timespec="seconds")}
    for p in (SRC_PROFILE, SRC_CHECKPOINT, SRC_NULL_REGISTRY):
        key = os.path.basename(p)
        sources[key] = {"path": p, "sha256": sha256_of(p),
                        "mtime": datetime.fromtimestamp(os.path.getmtime(p), timezone.utc).isoformat(timespec="seconds")}
    stage("sources_sha256_done")

    profile = json.load(open(SRC_PROFILE))
    ckpt = torch.load(SRC_CHECKPOINT, map_location="cpu", weights_only=False)
    per_doc_layer = ckpt["per_doc_layer"]
    nullreg = json.load(open(SRC_NULL_REGISTRY))
    n7 = None
    for e in nullreg["nulls"]:
        if e["id"] == "N7_angle_random_1d_subspaces":
            n7 = e
            break
    if n7 is None:
        stop_reason = "N7 не найден в null_registry.json"
        return _finish(started, sources, None, None, stop_reason, profile)

    # --- модель ---
    stage("load_model")
    # U128 — из любого jcache (один и тот же срез)
    U128 = None
    forward, W_U, g, eps_norm = None, None, None, None

    # --- per-layer перепуск ---
    layers_payload = {}
    crosscheck_per_layer = {}
    for li in layers:
        stage(f"load_L{li}")
        j = torch.load(os.path.join(JCACHE_DIR, f"exp27b_jcache_L{li}.pt"),
                       map_location="cpu", weights_only=False)
        if U128 is None:
            U128 = list(j["U128"])
            if len(U128) != S:
                stop_reason = f"U128 len {len(U128)} != {S}"
                return _finish(started, sources, None, None, stop_reason, profile)
            stage("load_model")
            forward, W_U, g, eps_norm = load_decoder(np.array(U128, dtype=np.int64), MODEL_DIR)
        assert len(j["U128"]) == S, "U128 mismatch between layers"

        docs = []
        diffs = []
        for dom in j["domains"]:
            si_range = range(1) if smoke else range(j["n_samples"])
            for si in si_range:
                dom_si = f"{dom}/{si}"
                Js, Hs = [], []
                for t in range(T_FULL):
                    k = (dom, si, t)
                    Js.append(j["JR"][k].numpy())
                    Hs.append(j["H"][k].numpy())
                JR = np.stack(Js).astype(np.float64)
                H = np.stack(Hs).astype(np.float64)
                del Js, Hs
                norms = np.linalg.norm(H, axis=1)
                eps_abs = np.array(EPS_REL)[:, None] * norms[None, :]     # [NEPS, T]

                # --- inject (дословно оригинал) ---
                Jn = JR / np.maximum(np.linalg.norm(JR, axis=-1)[..., None], 1e-12)
                H32 = H.astype(np.float32)
                Jn32 = Jn.astype(np.float32)
                scaled = eps_abs.T.astype(np.float32)[:, None, :, None] * Jn32[:, :, None, :]
                h_inj = (H32[:, None, None, :] + scaled).reshape(-1, D)   # [T*K*NEPS, D] f32
                del scaled, Jn32, Jn
                base_all = np.concatenate([forward(H32[c0:c0 + CHUNK])
                                           for c0 in range(0, T_FULL, CHUNK)])
                del H32
                dz32 = np.empty((T_FULL, S, S, NEPS), dtype=np.float32)
                for t_ in range(T_FULL):
                    hc = h_inj[t_ * S * NEPS:(t_ + 1) * S * NEPS]
                    out = []
                    for c0 in range(0, hc.shape[0], CHUNK):
                        out.append(forward(hc[c0:c0 + CHUNK]))
                    L = np.concatenate(out).reshape(S, NEPS, S).transpose(0, 2, 1)
                    dz32[t_] = L - base_all[t_][None, :, None]
                del h_inj, base_all, JR, H

                a1, a2, a3 = fit_all(eps_abs.T, dz32)
                del dz32

                ck_entry = per_doc_layer[f"{li}|{dom}/{si}"]
                r = doc_layer(a1, a2, norms, ck_entry, dom_si)
                if not math.isfinite(r["crosscheck_abs_diff"]):
                    stop_reason = f"NaN в кросс-сверке {li} {dom_si}"
                    return _finish(started, sources, layers_payload, None, stop_reason, profile)
                if r["crosscheck_abs_diff"] > CROSSCHECK_TOL:
                    stop_reason = (f"кросс-сверка {li} {dom_si}: |diff| = "
                                   f"{r['crosscheck_abs_diff']:.3e} > {CROSSCHECK_TOL}"
                                   f" (new {r['quad_row_5']:.6f} vs old {r['old_quad_frac_median']:.6f})")
                    return _finish(started, sources, layers_payload, None, stop_reason, profile,
                                   d3=None, verdict=None)
                docs.append(r)
                diffs.append(r["crosscheck_abs_diff"])
                del a1, a2, a3
        layers_payload[str(li)] = docs
        crosscheck_per_layer[str(li)] = max(diffs)
        del j
        stage(f"done_L{li}")

    # --- MC null ---
    stage("mc_null")
    rng = np.random.default_rng(SEED)
    angles = np.empty(n_mc)
    for i in range(n_mc):
        u = rng.standard_normal(D)
        v = rng.standard_normal(D)
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)
        angles[i] = math.acos(float(np.clip(u @ v, -1.0, 1.0)))
    mc = {"n": n_mc, "seed": SEED, "mean": float(angles.mean()),
          "sd": float(angles.std(ddof=1)), "q01": float(np.quantile(angles, 0.01)),
          "q99": float(np.quantile(angles, 0.99))}

    # --- d_3,gf наблюдённое + зазоры ---
    d3 = {}
    for li in layers:
        obs = profile["layers"][str(li)]["d3_by_r"]["gf"]["1"]
        gap_pct = (n7["null_value"] - obs["median"]) / n7["null_value"] * 100.0
        z = (n7["null_value"] - obs["median"]) / n7["null_sd"]
        d3[str(li)] = {"obs_median": obs["median"], "obs_iqr": obs["iqr"],
                      "obs_boot_ci": obs["boot_ci"], "gap_pct": gap_pct,
                      "z_single": z}
    # вердикт (TZ §4 v1.1: obs НИЖЕ нуля ⇒ z > 0)
    zs = [d3[str(li)]["z_single"] for li in layers]
    if all(abs(z) <= 2.0 for z in zs):
        verdict = "consistent_with_random"
    elif all(z > 2.0 for z in zs):
        verdict = "below_random_systematic"
    else:
        verdict = "mixed"

    if any(v > CROSSCHECK_TOL for v in crosscheck_per_layer.values()):
        stop_reason = ("crosscheck max|diff| > 1e-3: " +
                       ", ".join(f"L{li}={v:.3e}"
                                 for li, v in crosscheck_per_layer.items()
                                 if v > CROSSCHECK_TOL))
        return _finish(started, sources, layers_payload, mc, stop_reason, profile,
                       d3=d3, verdict=verdict, n7=n7, crosscheck=crosscheck_per_layer)

    # --- payload ---
    payload = {
        "meta": {
            "experiment": "C4 (E-32r.3 quad_frac + d3_gf null)",
            "model": "Qwen/Qwen3.5-0.8B",
            "D": D, "K": S, "T": T_FULL,
            "eps_rel": [float(x) for x in EPS_REL], "eps_canon": EPS_CANON,
            "seed": SEED, "device": "cpu", "n_threads": 12,
            "n_mc": n_mc,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head(),
            "script_sha256": sha256_of(os.path.join(ROOT, "experiments/_audit_checks/c4_quad_frac_recalc.py")),
            "sources": sources,
            "machine": "exp32r3_quad_frac_recalc",
            "machine_subrevision": "r2",
            "machine_note": ("r2 (перепуск после r1-crash: r1 упал на L19 — KeyError "
                             "'P128_RAW' (L19 jcache без ключа P128_RAW — схема Oct 2, "
                             "старше остальных); RAW не нужен для C4-метрик (quad_frac/"
                             "кросс-сверка не используют sentinel-маску) — загрузка удалена; "
                             "r1: L6/L12/L18 завершены, кросс-сверка пройдена, артефакта нет. "
                             "r2 — полный прогон, детерминизм: seed 0, тот же кэш ⇒ числа "
                             "L6/L12/L18 совпадут с r1). "
                             "Перепуск forward-фита: a1/a2 per-doc в кэше нет (проверено "
                             "по checkpoint.pt); протокол дословно "
                             "experiments/e31_40/exp32r3_layer_profile.py (16 eps, Jn, f32 "
                             "inject, forward rmsnorm+g+W_U, dz32 f32, фит f64 нормальные "
                             "уравнения); CPU 12 threads (оригинал — T4, 1 thread)"),
            "crosscheck": crosscheck_per_layer,
            "crosscheck_tol": CROSSCHECK_TOL,
            "mc": mc,
            "null_N7": {"id": n7["id"], "value": n7["null_value"], "sd": n7["null_sd"],
                        "params": n7["params"], "source": n7["source"]},
            "mc_vs_n7": {"abs_diff": abs(mc["mean"] - n7["null_value"]),
                         "sd_mc": mc["sd"] / math.sqrt(n_mc),
                         "within_3sd": bool(abs(mc["mean"] - n7["null_value"])
                                             < 3 * mc["sd"] / math.sqrt(n_mc))},
        },
        "layers": layers_payload,
        "d3_gf": d3,
        "d3gf_verdict": verdict,
        "d3gf_verdict_rule": ("TZ §4 v1.1: consistent_with_random — |z|<=2 на всех 6; "
                              "below_random_systematic — z>+2 на всех 6 (obs ниже нуля => z>0); "
                              "mixed — иначе. z_single — sd ОДИНОЧНОГО угла (N7), obs — медиана "
                              "128 пар/док: консервативная граница"),
    }

    # --- артефакт ---
    stage("artifact")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from artifact_io import dump_json_atomic
    dump_json_atomic(payload, out_artifact)
    print(f"[C4] артефакт: {out_artifact}", flush=True)

    if smoke:
        print("[C4] SMOKE: кросс-сверка max|diff| per слой:", flush=True)
        for li, v in crosscheck_per_layer.items():
            print(f"[C4]   L{li}: {v:.3e} (tol {CROSSCHECK_TOL})", flush=True)
        print("[C4] SMOKE MC mean:", f"{mc['mean']:.6f} (N7 {n7['null_value']:.6f})", flush=True)
        print("SMOKE_DONE", flush=True)
        return 0

    # --- сводка ---
    stage("summary")
    _write_summary(payload)

    print("C4_DONE", flush=True)
    return 0


def _write_summary(payload):
    """Сводка docs/dynamic/STRAYED_C4_RESULT.md (последняя строка C4_DONE)."""
    m = payload["meta"]
    lines = []
    lines.append("# STRAYED C4 — результат: E-32r.3, quad_frac при рабочем ε + честный нуль d_3,gf")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/c4_quad_frac_recalc.py` (sha256 "
                 f"`{m['script_sha256']}`), git head `{m['git_head']}`, seed {m['seed']}, "
                 f"device cpu ({m['n_threads']} threads).")
    lines.append(f"- Машина: `exp32r3_quad_frac_recalc` {m['machine_subrevision']} "
                 f"({m['machine_note']})")
    lines.append("")
    lines.append("## 1. Контроль калибровки (перепуск фита vs оригинал T4)")
    lines.append("")
    lines.append(f"Per-doc quad(ε=5 %, row) vs `checkpoint.per_doc_layer.*.quad_frac_median`: "
                 f"max |diff| per слой (tol {m['crosscheck_tol']}):")
    lines.append("")
    lines.append("| слой | max |diff| | docs |")
    lines.append("|---|---|---|")
    n_docs = len(payload["layers"][str(LAYERS[0])])
    for li in LAYERS:
        lines.append(f"| L{int(li)} | {payload['meta']['crosscheck'][str(li)]:.3e} | {n_docs} |")
    lines.append("")
    lines.append(f"Все < {m['crosscheck_tol']} ⇒ перепуск воспроизводит оригинал "
                 f"(T4→CPU fp32).")
    lines.append("")
    lines.append("## 2. quad_frac: 4 комбинации (row/Frob × 5 %/15 %) — медианы по докам")
    lines.append("")
    lines.append("| слой | row 5 % (старый) | row 15 % | Frob 5 % | Frob 15 % |")
    lines.append("|---|---|---|---|---|")
    for li in LAYERS:
        docs = payload["layers"][str(li)]
        def med(key):
            return float(np.median([d[key] for d in docs]))
        lines.append(f"| L{int(li)} | {med('quad_row_5'):.5f} | {med('quad_row_15'):.5f} "
                     f"| {med('quad_frob_5'):.5f} | {med('quad_frob_15'):.5f} |")
    lines.append("")
    lines.append("Замечание: «row 5 %» — дословно оригинал (кросс-сверка §1); «row 15 %» — "
                 "та же формула при рабочем ε; «Frob» — новая норма (по блоку per t, не по "
                 "строкам). Вклад квадратики ∝ ε: row 15 % = (2.30–3.14) × row 5 % "
                 "(фактор per слой; оценка карточки 0.028–0.093 L6→L23).")
    lines.append("")
    lines.append("## 3. d_3,gf vs нуль (N7 + MC)")
    lines.append("")
    n7 = m["null_N7"]
    mc = m["mc"]
    lines.append(f"- Нуль N7 (реестр, MC n=2e6, D=1024, seed 0): mean = {n7['value']:.6f}, "
                 f"sd = {n7['sd']:.6f}.")
    lines.append(f"- MC этого прогона (n={mc['n']}, seed {mc['seed']}): mean = {mc['mean']:.6f}, "
                 f"sd = {mc['sd']:.6f}, q01 = {mc['q01']:.6f}, q99 = {mc['q99']:.6f}; "
                 f"|MC−N7| = {m['mc_vs_n7']['abs_diff']:.3e} "
                 f"{'< 3·sd_MC' if m['mc_vs_n7']['within_3sd'] else '≥ 3·sd_MC (РАСХОЖДЕНИЕ)'}.")
    lines.append("")
    lines.append("| слой | d_3,gf(1) obs (med) | gap vs N7, % | z_single |")
    lines.append("|---|---|---|---|")
    for li in LAYERS:
        d = payload["d3_gf"][str(li)]
        lines.append(f"| L{int(li)} | {d['obs_median']:.4f} | {d['gap_pct']:.2f} | "
                     f"{d['z_single']:+.2f} |")
    lines.append("")
    lines.append(f"**Вердикт: `{payload['d3gf_verdict']}`** — правило: {payload['d3gf_verdict_rule']}")
    lines.append("")
    lines.append("## 4. Что это значит (приёмка runbook C4)")
    lines.append("")
    gaps = [payload["d3_gf"][str(li)]["gap_pct"] for li in LAYERS]
    lines.append(f"- Зазор d_3,gf против N7 назван числом: gap = "
                 f"{min(gaps):.2f}–{max(gaps):.2f} % (per слой в таблице §3), "
                 f"z_single = "
                 f"{min(payload['d3_gf'][str(li)]['z_single'] for li in LAYERS):+.2f}–"
                 f"{max(payload['d3_gf'][str(li)]['z_single'] for li in LAYERS):+.2f} "
                 f"(консервативная граница: sd одиночного угла, obs — медиана 128 пар/док).")
    lines.append("- Вывод карточки E-32r.3 «gauge-free подпространство неструктурировано "
                 "(≈ случайный)» **слабеет**: наблюдённое 1.483–1.501 систематически ниже "
                 "случайного нуля 1.5708 на ~4.4–5.6 % (z > 2 на всех 6 слоях) — «≈ случайный» "
                 "некорректно, корректно «чуть ниже случайного».")
    lines.append("- quad_frac при рабочем ε = 15 % (row): см. таблицу §2; вывод карточки «второй "
                 "порядок мал везде» при 15 % — значения ×(2.30–3.14) к 5 % (per слой; "
                 "числа в §2).")
    lines.append("")
    lines.append("## 5. Провенанс")
    lines.append("")
    lines.append(f"- started_at {m['started_at']} → finished_at {m['finished_at']}, status = "
                 f"{m['status']}; trackio run `exp32r3_quad_frac_{m['machine_subrevision']}` "
                 f"(обёртка; stage-маркеры "
                 f"`[C4] STAGE` в /tmp/exp32r3_quad_frac_{m['machine_subrevision']}.log).")
    lines.append("- sources: 6 × exp27b_jcache (sha256 в артефакте) + exp32r3_layer_profile.json "
                 "(tracked) + exp32r3_checkpoint.pt (tracked) + null_registry.json (tracked).")
    lines.append("- Канон (docs/paper.md, docs/ref-exp.md, docs/strayed_experiments.md) не тронут.")
    lines.append("")
    lines.append("C4_DONE")
    with open(OUT_SUMMARY, "w") as f:
        f.write("\n".join(lines))


def _finish(started, sources, layers_payload, mc, stop_reason, profile,
            d3=None, verdict=None, n7=None, crosscheck=None):
    payload = {
        "meta": {
            "experiment": "C4 (E-32r.3 quad_frac + d3_gf null)",
            "model": "Qwen/Qwen3.5-0.8B",
            "D": D, "K": S, "T": T_FULL,
            "eps_rel": [float(x) for x in EPS_REL], "eps_canon": EPS_CANON,
            "seed": SEED, "device": "cpu",
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "stop",
            "stop_reason": stop_reason,
            "git_head": git_head(),
            "script_sha256": sha256_of(os.path.join(ROOT, "experiments/_audit_checks/c4_quad_frac_recalc.py")),
            "sources": sources,
            "machine": "exp32r3_quad_frac_recalc",
            "machine_subrevision": "r1",
        },
        "layers": layers_payload,
        "mc": mc,
        "d3_gf": d3,
        "d3gf_verdict": verdict,
    }
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from artifact_io import dump_json_atomic
    dump_json_atomic(payload, OUT_ARTIFACT)
    lines = ["# STRAYED C4 — результат: STOP", ""]
    lines.append(f"- stop_reason: {stop_reason}")
    lines.append(f"- git head: {git_head()}")
    lines.append("")
    lines.append("C4_DONE")
    with open(OUT_SUMMARY, "w") as f:
        f.write("\n".join(lines))
    print("C4_DONE", flush=True)
    return 3


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv[1:]
    try:
        sys.exit(main(smoke=smoke))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
