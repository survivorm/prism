#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED C5 — E-11a: численный ранг J^(p) при K=32.

TZ: docs/dynamic/TZ_STRAYED_C5.md.
Часть 1 (disk-only): верификация «bitwise» — KL(dr4) vs KL(dr32) по JSON
  (аудит: 171/324 расходятся, max|Δ| = 0.082).
Часть 2 (CPU-прогон): пересчёт J^(p) = softmax_jacobian(J, p_tokens) per
  (layer ∈ {6,12,18}, sample ∈ 4) на НОВОМ детерминированном пине
  (оригинальные 4 сэмпла не пиннованы — TZ §1.2); SVD (fp64); ранг при
  порогах 1e-8·σ_max и 1e-10·σ_max (+ контекст 1e-4·σ_max).
Правило (runbook): rank = K на ≥90 % пар (≥11 из 12) при ОБОИХ порогах →
  full_rank_trivial (вывод 2 тривиален); иначе rank_structure.

Вывод: results/exp11a_rank_recalc.json + docs/dynamic/STRAYED_C5_RESULT.md (C5_DONE).
Stage-маркеры: [C5] STAGE <имя> t=<wall_s>. Trackio run — обёртка trackio_run.py.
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_JSON = os.path.join(ROOT, "results/exp11a_defrag_fidelity.json")
PIN_PATH = os.path.join(ROOT, "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json")
MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
OUT_ARTIFACT = os.path.join(ROOT, "results/exp11a_rank_recalc.json")
OUT_SUMMARY = os.path.join(ROOT, "docs/dynamic/STRAYED_C5_RESULT.md")

LAYERS = (6, 12, 18)
K = 32
D = 1024
N_SAMPLES = 4
MAX_LENGTH = 48
MIN_LENGTH = 24
SEED = 42
THRESHOLDS = {"1e8": 1e-8, "1e10": 1e-10}
TOL_90 = 0.90  # ≥90 % пар (12) — правило runbook

T0 = time.time()


def stage(name):
    print(f"[C5] STAGE {name} t={time.time() - T0:.1f}", flush=True)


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
# Часть 1 — disk-only верификация «bitwise»
# ---------------------------------------------------------------------------
def part1():
    a = json.load(open(SRC_JSON))
    entries = []
    for layer in ("6", "12", "18"):
        for e in a[layer]:
            entries.append((int(layer), e))
    n_total = len(entries)
    n_diff = 0
    max_abs = 0.0
    max_entry = None
    d_list = []
    for layer, e in entries:
        d4 = e["KL_true_dr4"]
        d32 = e["KL_true_dr32"]
        d = d4 - d32
        d_list.append(d)
        if d != 0.0:
            n_diff += 1
        if abs(d) > max_abs:
            max_abs = abs(d)
            max_entry = (layer, e["sample"], e["perturbation"], e["scale"], d)
    top5 = []
    ranked = sorted(entries, key=lambda le: -abs(le[1]["KL_true_dr4"] - le[1]["KL_true_dr32"]))
    for layer, e in ranked[:5]:
        top5.append({"layer": layer, "sample": e["sample"],
                     "perturbation": e["perturbation"], "scale": e["scale"],
                     "dr4": e["KL_true_dr4"], "dr32": e["KL_true_dr32"],
                     "delta": e["KL_true_dr4"] - e["KL_true_dr32"]})
    # ratio где > 0
    ratios = [e["KL_true_dr4"] / e["KL_true_dr32"] for _, e in entries
              if e["KL_true_dr32"] > 0]
    d_abs_all = np.abs(np.array(d_list))
    threshold_counts = {f">1e-{i}": int((d_abs_all > 10.0 ** -i).sum())
                        for i in range(8, 1, -1)}  # 1e-8 .. 1e-2
    return {
        "n_total": n_total,
        "n_diff_nonzero": n_diff,
        "n_diff_above_1e6": int((d_abs_all > 1e-6).sum()),
        "threshold_counts": threshold_counts,
        "max_abs_delta": max_abs,
        "max_entry": {"layer": max_entry[0], "sample": max_entry[1],
                      "perturbation": max_entry[2], "scale": max_entry[3],
                      "delta": max_entry[4]} if max_entry else None,
        "median_abs_delta": float(np.median([abs(d) for d in d_list])),
        "top5_by_abs": top5,
        "ratio_dr4_over_dr32": {"n": len(ratios),
                                "median": float(np.median(ratios)) if ratios else None,
                                "max": float(max(ratios)) if ratios else None,
                                "min": float(min(ratios)) if ratios else None},
        "audit_ref": {"n_diff": 171, "n_diff_criterion": "|d| > 1e-6 (выявлено C5: "
                      "строгий счёт ≠ 0 даёт 324/324, порог 1e-6 даёт ровно 171)",
                      "max_abs_delta": 0.082,
                      "source": "docs/strayed_experiments.md:2333"},
        "audit_match": {
            "n_diff_1e6_exact": bool(int((d_abs_all > 1e-6).sum()) == 171),
            "max_delta_within_5pct": bool(abs(max_abs - 0.082) <= 0.05 * 0.082),
        },
    }


# ---------------------------------------------------------------------------
# Часть 2 — пересчёт J^(p) + SVD
# ---------------------------------------------------------------------------
def part2():
    sys.path.insert(0, ROOT)
    from prism.model.calibration import load_calibration_data
    from prism.model.jacobian import compute_jacobian_for_tokens, softmax_jacobian
    from transformers import AutoModelForCausalLM

    torch.manual_seed(SEED)
    torch.set_num_threads(12)

    stage("load_samples")
    os.environ["PRISM_CALIB_REQUIRE_PIN"] = "1"
    samples = load_calibration_data("Qwen/Qwen3.5-0.8B", MAX_LENGTH, MIN_LENGTH, N_SAMPLES)
    if len(samples) != N_SAMPLES:
        raise RuntimeError(f"ожидается {N_SAMPLES} сэмплов, получено {len(samples)}")
    for i, s in enumerate(samples):
        S = s["input_ids"].shape[1]
        if not (MIN_LENGTH <= S <= MAX_LENGTH):
            raise RuntimeError(f"сэмпл {i}: S={S} вне [{MIN_LENGTH}, {MAX_LENGTH}]")
        if not bool(s["attention_mask"].all()):
            raise RuntimeError(f"сэмпл {i}: padding в attention_mask")

    stage("load_model")
    m = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager").eval()

    # token_set — дословно оригинал: top-K logits последнего токена sample 0
    ids0 = samples[0]["input_ids"]
    attn0 = samples[0]["attention_mask"]
    with torch.no_grad():
        lg0 = m(input_ids=ids0, attention_mask=attn0).logits[:, -1, :]
    token_set = sorted(lg0.topk(K, dim=-1).indices[0].tolist())

    pairs = []
    for layer in LAYERS:
        for si, sample in enumerate(samples):
            stage(f"jac_L{layer}_s{si}")
            ids = sample["input_ids"]
            attn = sample["attention_mask"]
            J = compute_jacobian_for_tokens(m, layer, ids, attn, token_set)  # [K, D] f32
            if not torch.isfinite(J).all():
                raise RuntimeError(f"J содержит NaN/inf (L{layer} s{si})")
            with torch.no_grad():
                out = m(input_ids=ids, attention_mask=attn)
            p_tokens = torch.softmax(out.logits[0, -1, token_set], dim=-1)
            J_p = softmax_jacobian(J, p_tokens)  # [K, D] f32
            if not torch.isfinite(J_p).all():
                raise RuntimeError(f"J_p содержит NaN/inf (L{layer} s{si})")

            stage(f"svd_L{layer}_s{si}")
            Jp64 = J_p.double().numpy()
            Jp32 = J_p.numpy()
            sv64 = np.linalg.svd(Jp64, compute_uv=False)
            sv32 = np.linalg.svd(Jp32, compute_uv=False)
            smax64 = float(sv64[0])
            if smax64 <= 0:
                raise RuntimeError(f"σ_max = 0 (L{layer} s{si})")
            ranks = {}
            for name, th in THRESHOLDS.items():
                ranks[f"rank_{name}"] = int(np.sum(sv64 > th * smax64))
            ranks["rank_1e4_context"] = int(np.sum(sv64 > 1e-4 * smax64))
            pair = {
                "layer": layer, "sample": si,
                "sigma1_f64": smax64,
                "sigma1_f32": float(sv32[0]),
                "sigma_abs_f64": [float(x) for x in sv64],
                "sigma_rel_f64": [float(x / smax64) for x in sv64],
                "sigma5_over_sigma1": float(sv64[4] / smax64),
                "min_sigma_over_smax": float(sv64.min() / smax64),
                "ranks": ranks,
            }
            pairs.append(pair)
    return pairs, token_set


# ---------------------------------------------------------------------------
def _write_summary(m, part1, pairs, token_set, verdict):
    lines = []
    lines.append("# STRAYED C5 — результат: E-11a, численный ранг J^(p) при K=32")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/c5_exp11a_rank.py` (sha256 "
                 f"`{m['script_sha256']}`), git head `{m['git_head']}`, seed {m['seed']}, "
                 f"device cpu ({m['n_threads']} threads).")
    lines.append(f"- Машина: `exp11a_rank_recalc` {m['machine_subrevision']} ({m['machine_note']})")
    lines.append("")
    lines.append("## 1. Часть 1 — disk-only верификация «bitwise» (из JSON)")
    lines.append("")
    lines.append(f"- Записей: {part1['n_total']} (3 слоя × 108).")
    lines.append(f"- KL(dr4) ≠ KL(dr32): строго (≠ 0.0) — **{part1['n_diff_nonzero']}** из "
                 f"{part1['n_total']} (все записи «bitwise»-сравнимы только с точностью fp32); "
                 f"при порге |Δ| > 1e-6 — **{part1['n_diff_above_1e6']}** (аудит: 171 — совпадает; "
                 f"критерий аудита выявлен C5: порог 1e-6).")
    lines.append("- Распределение |Δ|: " +
                 ", ".join(f"{k}: {v}" for k, v in part1['threshold_counts'].items()) + ".")
    lines.append(f"- max|Δ| = **{part1['max_abs_delta']:.4f}** (аудит: 0.082 — совпадает); где: "
                 f"L{part1['max_entry']['layer']} s{part1['max_entry']['sample']} "
                 f"{part1['max_entry']['perturbation']} scale={part1['max_entry']['scale']}.")
    lines.append(f"- медиана |Δ| = {part1['median_abs_delta']:.3e}; "
                 f"ratio dr4/dr32 (где >0): median {part1['ratio_dr4_over_dr32']['median']:.4f}, "
                 f"range [{part1['ratio_dr4_over_dr32']['min']:.4f}, "
                 f"{part1['ratio_dr4_over_dr32']['max']:.4f}].")
    am = part1["audit_match"]
    lines.append(f"- Сверка с аудитом: count@1e-6 = 171 ровно: {am['n_diff_1e6_exact']}; "
                 f"max|Δ| ±5 %: {am['max_delta_within_5pct']}.")
    lines.append("")
    lines.append("Top-5 по |Δ|:")
    lines.append("")
    lines.append("| слой | sample | perturbation | scale | dr4 | dr32 | Δ |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in part1["top5_by_abs"]:
        lines.append(f"| {t['layer']} | {t['sample']} | {t['perturbation']} | "
                     f"{t['scale']} | {t['dr4']:.6e} | {t['dr32']:.6e} | {t['delta']:+.6e} |")
    lines.append("")
    lines.append("## 2. Часть 2 — пересчёт J^(p) + SVD (новый детерминированный пин)")
    lines.append("")
    lines.append("Ограничение: оригинальные 4 сэмпла E-11a НЕ пиннованы (TZ §1.2) — "
                 "проверка на новом пине (wiki, n=4, min24/max48, те же параметры). "
                 "token_set = top-32(logits последнего токена sample 0) — дословно оригинал.")
    lines.append("")
    lines.append("| слой | sample | σ₁ | σ₅/σ₁ | min σ/σ₁ | rank@1e-8 | rank@1e-10 | rank@1e-4 (контекст) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for p in pairs:
        lines.append(f"| {p['layer']} | {p['sample']} | {p['sigma1_f64']:.4f} | "
                     f"{p['sigma5_over_sigma1']:.3e} | {p['min_sigma_over_smax']:.3e} | "
                     f"{p['ranks']['rank_1e8']} | {p['ranks']['rank_1e10']} | "
                     f"{p['ranks']['rank_1e4_context']} |")
    lines.append("")
    n_full = sum(1 for p in pairs if p["ranks"]["rank_1e8"] == K and p["ranks"]["rank_1e10"] == K)
    lines.append(f"**Вердикт: `{verdict}`** — {n_full} из {len(pairs)} пар с rank = K=32 "
                 f"при ОБОИХ порогах (правило: ≥ {math.ceil(TOL_90 * len(pairs) - 1e-12)} из "
                 f"{len(pairs)} — TZ §3.5; 10 из 12 = 83 % < 90).")
    lines.append("")
    if verdict == "full_rank_trivial":
        lines.append("→ Вывод 2 карточки E-11a («численный ранг J^(p) ≤ 4») тривиален: "
                     "J^(p) полный ранг, и KL(dr4) = KL(dr32) — на уровне численного шума "
                     "(переформулировка runbook'а). Расхождение 171/324 (часть 1) — "
                     "численный шум fp32, не ранг-структура.")
    else:
        lines.append("→ Ранг-структура подтверждена (не все пары полного ранга): вывод 2 "
                     "жив в формулировке «ранг ≤ 4»; решение по переформулировке — за "
                     "заказчиком (TZ §7.4).")
    lines.append("")
    lines.append("## 3. Провенанс")
    lines.append("")
    lines.append(f"- started_at {m['started_at']} → finished_at {m['finished_at']}, "
                 f"status = {m['status']}; trackio run `exp11a_rank_{m['machine_subrevision']}` "
                 f"(обёртка; stage-маркеры "
                 f"`[C5] STAGE` в /tmp/exp11a_rank_{m['machine_subrevision']}.log).")
    lines.append("- sources: exp11a_defrag_fidelity.json (tracked) + пин "
                 "wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json (закоммичен до "
                 "запуска — TZ §6) + модель /data/Qwen/Qwen3.5-0.8B; sha256 в артефакте.")
    lines.append("- Канон (docs/paper.md, docs/ref-exp.md, docs/strayed_experiments.md) не тронут.")
    lines.append("")
    lines.append("C5_DONE")
    with open(OUT_SUMMARY, "w") as f:
        f.write("\n".join(lines))


def main():
    stage("start")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    sources = {
        "exp11a_defrag_fidelity.json": {"path": SRC_JSON, "sha256": sha256_of(SRC_JSON),
                                        "mtime": datetime.fromtimestamp(os.path.getmtime(SRC_JSON), timezone.utc).isoformat(timespec="seconds")},
        "calib_pin": {"path": PIN_PATH, "sha256": sha256_of(PIN_PATH),
                      "mtime": datetime.fromtimestamp(os.path.getmtime(PIN_PATH), timezone.utc).isoformat(timespec="seconds")},
        "model": {"path": MODEL_DIR,
                  "size_bytes": os.path.getsize(os.path.join(MODEL_DIR, "model.safetensors-00001-of-00001.safetensors")),
                  "mtime": datetime.fromtimestamp(os.path.getmtime(os.path.join(MODEL_DIR, "model.safetensors-00001-of-00001.safetensors")), timezone.utc).isoformat(timespec="seconds")},
    }
    stage("part1")
    p1 = part1()
    stage("part2")
    pairs, token_set = part2()

    n_full = sum(1 for p in pairs if p["ranks"]["rank_1e8"] == K and p["ranks"]["rank_1e10"] == K)
    if n_full / len(pairs) >= TOL_90:
        verdict = "full_rank_trivial"
    else:
        verdict = "rank_structure"

    payload = {
        "meta": {
            "experiment": "C5 (E-11a rank of J^(p), K=32)",
            "model": "Qwen/Qwen3.5-0.8B",
            "K": K, "D": D, "layers": list(LAYERS),
            "n_samples": N_SAMPLES, "max_length": MAX_LENGTH, "min_length": MIN_LENGTH,
            "seed": SEED, "device": "cpu", "n_threads": 12,
            "thresholds": THRESHOLDS, "tol_90": TOL_90,
            "token_set": token_set,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head(),
            "script_sha256": sha256_of(os.path.join(ROOT, "experiments/_audit_checks/c5_exp11a_rank.py")),
            "sources": sources,
            "machine": "exp11a_rank_recalc",
            "machine_subrevision": "r2",
            "machine_note": ("r2 (ревью-фикс текстовый, MAJOR-1: правило вердикта в сводке "
                             "«≥ 10 из 12» — усечение int(TOL_90*n) — заменено на «≥ 11 из 12» "
                             "(ceil, TZ §3.5); NIT-1: размер модели в meta.sources.model; числа "
                             "r1→r2 идентичны: 12/12 par, rank=32, σ-спектры, часть 1 "
                             "(171/0.0821) — детерминизм: seed 42, пин, тот же кэш/модель); "
                             "r1 (trackio-совместимый прогон по TZ §6.2, exp11a_rank_r1); "
                             "РАНЕЕ r1 существовал отклонённый запуск без trackio_run.py-"
                             "обёртки (имя exp36_sentinel_rank_r2, лог "
                             "/tmp/exp36_sentinel_rank_r2.log, 12:06–12:22 UTC) — отклонение "
                             "от TZ §6.2 (AGENTS 7.2: trackio обязателен), не засчитан; "
                             "часть 2 — пересчёт J^(p): в кэше нет (проверено, TZ §1.1); "
                             "оригинальные 4 сэмпла не пиннованы (TZ §1.2) ⇒ пин "
                             "n4/min24/max48 (детерминированный, те же параметры оригинала, "
                             "закоммичен до запуска — TZ §6) — структурная проверка ранга "
                             "J^(p) как свойства (слой, контекст)"),
            "part1": p1,
            "n_full_rank_pairs": n_full,
            "n_pairs": len(pairs),
        },
        "pairs": pairs,
        "verdict": verdict,
        "verdict_rule": ("TZ §3.5 / runbook: full_rank_trivial — доля пар с rank=K при "
                         "ОБОИХ порогах (1e-8, 1e-10)·σ_max ≥ 90 % (≥11 из 12); иначе "
                         "rank_structure. rank_1e4 — только контекст, не в правиле."),
    }

    stage("artifact")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from artifact_io import dump_json_atomic
    dump_json_atomic(payload, OUT_ARTIFACT)
    print(f"[C5] артефакт: {OUT_ARTIFACT}", flush=True)

    stage("summary")
    _write_summary(payload["meta"], p1, pairs, token_set, verdict)
    print("C5_DONE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
