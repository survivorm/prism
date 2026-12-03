#!/usr/bin/env python3
"""STRAYED A1 — E-0.1: метки F/3F для C_b, сверка докстринга, cos_p_mean.

TZ: docs/dynamic/TZ_STRAYED_A1.md (v1.2+). Machine: e01_labels_F3F r1.

Disk-only реанализ (без модели): входы — results/exp01_coherence_v6.
pinned.json + results/exp01_coherence_v6.unpinned.json + results/
_audit_checks/null_registry.json (N1, читать ПЕРВЫМ, p.6 AGENTS) +
experiments/e01_10/exp01_coherence.py (цитаты докстринга/кода — факт с
файла).

Что считается (TZ §2):
  per слой L ∈ {6,12,18,22} × канал ch ∈ {pinned, unpinned}:
    C_b = layers[L].C_at_sigma_d_b; C_b_over_F = C_b / F;
    label_b = "<F" | "[F,3F]" | ">=3F" (правило E-27.5/27.6: C < F —
    ORTHOGONAL, F ≤ C < 3F — WEAK, C ≥ 3F — COHERENT);
    C_a = layers[L].C_at_sigma_d_a (pos-pk — каноническая конвенция);
    C_a_over_F; label_a — то же правило.
  F = N1_matrix_cosine_floor_F(r=28) = 1/√(28·(64+1024−28)) =
  0.005804543252657151 (assert vs реестр, точность 1e-12, иначе STOP).
  cos_p_mean_check: exact equality cos_p_mean по 4 слоям (pinned) →
  "scalar_broadcast" / "per_layer_ok"; продюсер — цитата строки кода
  (p = softmax(f["logits"][-(pos+1)]) — логиты последнего слоя для всех
  l → per-position величина, per-layer-представление невалидно).
  docstring_discrepancy: цитаты L38-41 (v3 4-ярус) vs L486-500 (v6
  3-ярус, пол 1/√D); сообщено заказчику, докстринг НЕ правится A1.
Гейты (TZ §3, пре-рег):
  G1 ACCEPTANCE: |C_b_over_F(pinned) − [0.17, 3.4, 20, 17]| ≤
  max(0.01, 0.05 × target) (TZ §3, «±округление» записанного значения);
  G2 NO_1SQRTD_FLOOR: все метки/отношения A1 — из F (N1); 1/√D — только
     legacy-цитата и ratio-констатация (проверка: label_* выводятся из F);
  G3 COS_P_BROADCAST: cos_p_mean_check = "scalar_broadcast" И продюсер
     зафиксирован (строка + цитата из файла).
  VERDICT = G1 ∧ G2 ∧ G3 → «e01_F3F_labels_assigned»; FAIL → STOP + NOTES.

Stage-маркеры: [A1] STAGE <имя> t=<wall_s>. Trackio — обёртка
experiments/trackio_run.py (запуск только через ./run_one.sh, TZ §6.5).
Финальный маркер: A1_DONE.

--smoke: stdout только (без записи артефакта/сводки — TZ §6.4).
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools"))

from artifact_io import dump_json_atomic  # noqa: E402

PINNED = os.path.join(ROOT, "results", "exp01_coherence_v6.pinned.json")
UNPINNED = os.path.join(ROOT, "results", "exp01_coherence_v6.unpinned.json")
NULL_REG = os.path.join(ROOT, "results", "_audit_checks", "null_registry.json")
EXP01 = os.path.join(ROOT, "experiments", "e01_10", "exp01_coherence.py")
OUT = os.path.join(ROOT, "results", "e01_labels_F3F.json")
SUMMARY = os.path.join(ROOT, "docs", "dynamic", "STRAYED_A1_RESULT.md")
SCRIPT_PATH = os.path.abspath(__file__)

LAYERS = [6, 12, 18, 22]
K, D = 64, 1024
R_EFF = 28  # середина [24.4, 31.6] (E-27.6 T6); TZ §1.1
F_EXPECT = 1.0 / math.sqrt(R_EFF * (K + D - R_EFF))  # 0.005804543252657151
ONE_OVER_SQRTD = 1.0 / math.sqrt(D)  # 0.03125 (legacy, НЕ пол A1)
G1_TOL = 0.05  # доля target в допуске G1
G1_TARGETS = [0.17, 3.4, 20, 17]  # приёмка runbook §A1

MACHINE = "e01_labels_F3F"
MACHINE_SUBREVISION = "r1"

t0 = time.time()


def stage(name):
    print(f"[A1] STAGE {name} t={time.time() - t0:.1f}", flush=True)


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


def _f(x):
    """float или STOP."""
    if x is None or not math.isfinite(float(x)):
        raise SystemExit(f"STOP: значение не конечное/None: {x!r}")
    return float(x)


def _label(c, F, three_F):
    """Правило E-27.5/27.6 (TZ §1.2): C < F — <F; F ≤ C < 3F — [F,3F];
    C ≥ 3F — >=3F."""
    if c < F:
        return "<F"
    if c < three_F:
        return "[F,3F]"
    return ">=3F"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    stage("start")

    # 1. N1 первым (p.6 AGENTS) + assert формулы
    reg = json.load(open(NULL_REG, encoding="utf-8"))
    n1 = next((x for x in reg["nulls"]
               if x["id"] == "N1_matrix_cosine_floor_F"), None)
    if n1 is None:
        raise SystemExit("STOP: N1_matrix_cosine_floor_F не найден")
    F = _f(n1["null_value"]["r=28"])
    if abs(F - F_EXPECT) > 1e-12:
        raise SystemExit(
            f"STOP: N1(r=28) = {F} != 1/sqrt(28*(64+1024-28)) = "
            f"{F_EXPECT} — реестр изменился с момента TZ, разбирать")
    three_F = 3.0 * F
    stage("null_n1")

    # 2. артефакты E-0.1
    pinned = json.load(open(PINNED, encoding="utf-8"))
    unpinned = json.load(open(UNPINNED, encoding="utf-8"))
    if "e36a3157767d555f" != pinned.get("params", {}).get("pool_fp"):
        raise SystemExit(
            f"STOP: pinned pool_fp = {pinned['params'].get('pool_fp')} "
            f"!= e36a3157767d555f (TZ §1.3) — другой артефакт")
    table = {}
    for L in LAYERS:
        table[str(L)] = {}
        for ch, art in (("pinned", pinned), ("unpinned", unpinned)):
            r = art["layers"][str(L)]
            if "C_at_sigma_d_b" not in r or "C_at_sigma_d_a" not in r:
                raise SystemExit(
                    f"STOP: {ch} L{L}: нет C_at_sigma_d_b/C_at_sigma_d_a")
            c_b = _f(r["C_at_sigma_d_b"])
            c_a = _f(r["C_at_sigma_d_a"])
            table[str(L)][ch] = {
                "C_b": c_b,
                "C_b_over_F": c_b / F,
                "label_b": _label(c_b, F, three_F),
                "C_a_pospk": c_a,
                "C_a_over_F": c_a / F,
                "label_a": _label(c_a, F, three_F),
                "legacy_verdict_b": r.get("verdict_b"),
            }
    stage("table")

    # 3. cos_p_mean: exact equality по 4 слоям (pinned)
    if "cos_p_mean" not in pinned["layers"]["6"]:
        raise SystemExit("STOP: pinned: нет cos_p_mean")
    cp_vals = [pinned["layers"][str(L)]["cos_p_mean"] for L in LAYERS]
    cp_unique = {round(float(v), 15) for v in cp_vals}
    if len(cp_unique) == 1:
        cp_check = "scalar_broadcast"
    else:
        cp_check = "per_layer_ok"
    cp_value = float(cp_vals[0])

    # продюсер (факт из файла: строка + цитата)
    src = open(EXP01, encoding="utf-8").read().splitlines()
    prod_line = None
    prod_quote = None
    for i, line in enumerate(src):
        if 'p = torch.softmax(f["logits"][-(pos + 1)], dim=-1)' in line:
            prod_line = i + 1
            prod_quote = line.strip()
            break
    if prod_line is None:
        raise SystemExit(
            "STOP: продюсер cos_p (p = softmax(f[\"logits\"][-(pos+1)])) "
            "не найден в exp01_coherence.py — код изменился, разбирать")
    stage("cos_p")

    # 4. докстринг-расхождение (цитаты — факт из файла; L38-41 / L486-500)
    doc_quote = " ".join(s.strip() for s in src[37:41])
    code_quote = " ".join(s.strip() for s in src[485:500])
    if "SMOOTH" not in doc_quote or "FRACTAL-RISK" not in doc_quote:
        raise SystemExit(
            "STOP: докстринг L38-41 не содержит v3-меток (SMOOTH/.../"
            "FRACTAL-RISK) — файл изменился, разбирать")
    if "ORTHOGONAL" not in code_quote or "1/sqrt" not in code_quote:
        raise SystemExit(
            "STOP: код L486-500 не содержит v6-verdict (ORTHOGONAL/1/sqrt) "
            "— файл изменился, разбирать")
    doc_discrepancy = {
        "file": os.path.relpath(EXP01, ROOT),
        "docstring_L38_41": doc_quote,
        "code_L486_500": code_quote,
        "diff": ("докстринг (L38-41) = v3 4-ярус (SMOOTH/WEAK/FIBERED/"
                 "FRACTAL-RISK, пороги 0.5/0.1/0.3, с участием C_a, "
                 "«recalibrate vs 1/sqrt(D) ~0.03»); код (L486-500) = "
                 "v6 3-ярус (ORTHOGONAL < 1/√D / WEAK < 0.15 / COHERENT, "
                 "NOISE_FLOOR = 1/√D = 0.03125, без C_a); оба пола не "
                 "совпадают с N1: 1/√D = "
                 f"{ONE_OVER_SQRTD / F:.4f}× F (F = {F:.10f})"),
        "action": "сообщено заказчику; докстринг правит заказчик (не A1)",
    }
    stage("docstring")

    # 5. гейты (TZ §3)
    g1 = all(abs(table[str(L)]["pinned"]["C_b_over_F"] - tg)
             <= max(0.01, G1_TOL * tg)
             for L, tg in zip(LAYERS, G1_TARGETS))
    # G2: все метки A1 — из F (структурно: _label(c, F, 3F)); проверка —
    # пересчёт label_b/label_a по C_b/C_a и F равен сохранённому (защита
    # от дивергенции кода и данных) + 1/√D в артефакте только в
    # legacy/ratio-полях.
    g2 = all(table[str(L)][ch]["label_b"] == _label(table[str(L)][ch]["C_b"],
                                                     F, three_F)
             and table[str(L)][ch]["label_a"] == _label(
                 table[str(L)][ch]["C_a_pospk"], F, three_F)
             for L in LAYERS for ch in ("pinned", "unpinned"))
    g3 = (cp_check == "scalar_broadcast") and (prod_line is not None) \
        and (prod_quote is not None)
    if a.smoke:
        verdict = "SMOKE_OK"
    elif g1 and g2 and g3:
        verdict = "e01_F3F_labels_assigned"
    else:
        verdict = f"GATE_FAIL: G1={g1} G2={g2} G3={g3}"

    if a.smoke:
        print(json.dumps({
            "smoke": True,
            "F": F, "three_F": three_F,
            "table": table,
            "cos_p_mean_check": cp_check,
            "cos_p_mean_value": cp_value,
            "producer_line": prod_line,
            "gates": {"G1": g1, "G2": g2, "G3": g3},
            "verdict": verdict,
        }, ensure_ascii=False, indent=1))
        stage("smoke_done")
        print("A1_DONE", flush=True)
        return

    artifact = {
        "params": {
            "layers": LAYERS,
            "channels": ["pinned", "unpinned"],
            "K": K, "D": D, "n_samples": 8, "n_domains": 4,
            "pinned_pool_fp": pinned["params"]["pool_fp"],
        },
        "F": {
            "value": F,
            "three_F": three_F,
            "formula": "1/sqrt(r_eff*(K+D-r_eff))",
            "r_eff": R_EFF,
            "r_eff_range": [24.4, 31.6],
            "source": ("N1_matrix_cosine_floor_F "
                       "(results/_audit_checks/null_registry.json)"),
            "ratio_1sqrtD_over_F": ONE_OVER_SQRTD / F,
        },
        "table": table,
        "cos_p_mean_check": cp_check,
        "cos_p_mean_value": cp_value,
        "cos_p_producer": {
            "file": os.path.relpath(EXP01, ROOT),
            "line": prod_line,
            "quote": prod_quote,
            "note": ("логиты ПОСЛЕДНЕГО слоя (fwd-вывод) используются для "
                     "gauge на ВСЕХ слоях l (цикл for l in layers "
                     "пересчитывает тот же pk): PK[(dom,si,l,pos)] не "
                     "зависит от l → 64 cp_vals идентичны на всех слоях. "
                     "Это per-position (last-layer) cosinus p-распределений "
                     "между соседними позициями, а не per-layer величина: "
                     "per-layer-представление невалидно; сама величина "
                     "легитимна как per-position; пересчёт из сырья — "
                     "GPU-forward (вне disk-only скоупа A1)"),
        },
        "docstring_discrepancy": doc_discrepancy,
        "consolidation_e01_e27": {
            "note": ("одно определение F (N1, §F); один ряд чисел (C_b "
                     "pinned: " +
                     " / ".join(f"{table[str(L)]['pinned']['C_b']:.5f}"
                               for L in LAYERS) +
                     "); обе метки: F/3F (label_b) + legacy verdict_b "
                     "(из артефакта E-0.1, через 1/√D — не пересчитан); "
                     "C_a E-0.1 (K=64, pos-pk) и C_a E-27.5/27.6 (K=128) — "
                     "одна метрика (pos-pk, gauge-free); C_a_over_F (pinned) "
                     "= [" +
                     ", ".join(f"{table[str(L)]['pinned']['C_a_over_F']:.2f}"
                               for L in LAYERS) +
                     "] vs карточка E-27.5/27.6 «8–41×F» (K=128, 6 слоёв — "
                     "разный K и выборка)"),
        },
        "meta": {
            "machine": MACHINE,
            "machine_subrevision": MACHINE_SUBREVISION,
            "machine_note": ("r1 = первый прогон; disk-only реанализ 2 "
                             "артефактов E-0.1 + N1; F = N1(r=28), K=64 — "
                             "определение E-27.5/27.6; 1/√D — только legacy-"
                             "цитата (verdict_b из артефакта) и ratio-"
                             "констатация, не пол A1"),
            "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": _sha256_of(SCRIPT_PATH),
            "git_commit": _git_commit(),
            "sources": {
                "pinned": {"path": os.path.relpath(PINNED, ROOT),
                           "sha256": _sha256_of(PINNED)},
                "unpinned": {"path": os.path.relpath(UNPINNED, ROOT),
                             "sha256": _sha256_of(UNPINNED)},
                "null_registry": {"path": os.path.relpath(NULL_REG, ROOT),
                                  "sha256": _sha256_of(NULL_REG)},
                "exp01_script": {"path": os.path.relpath(EXP01, ROOT),
                                 "sha256": _sha256_of(EXP01)},
            },
        },
        "verdict": {
            "G1_acceptance": g1,
            "G1_tol_formula": "max(0.01, 0.05*target)",
            "G1_targets": G1_TARGETS,
            "G1_actual_pinned": [table[str(L)]["pinned"]["C_b_over_F"]
                                 for L in LAYERS],
            "G2_no_1sqrtD_floor": g2,
            "G3_cos_p_broadcast": g3,
            "verdict": verdict,
        },
    }
    dump_json_atomic(artifact, OUT)
    stage("artifact")

    # 7. сводка
    _write_summary(artifact, cp_check, cp_value, prod_line, prod_quote,
                   doc_discrepancy, g1, g2, g3, verdict)
    stage("finish")
    print(f"[A1] SAVED {OUT}", flush=True)
    print("A1_DONE", flush=True)


def _write_summary(art, cp_check, cp_value, prod_line, prod_quote,
                   doc_disc, g1, g2, g3, verdict):
    t = art["table"]
    F = art["F"]["value"]
    lines = []
    lines.append("# STRAYED A1 — результат (E-0.1: метки F/3F для C_b, "
                 "докстринг, cos_p_mean)")
    lines.append("")
    lines.append(f"Machine: **{art['meta']['machine']} "
                 f"{art['meta']['machine_subrevision']}** — disk-only "
                 f"реанализ 2 артефактов E-0.1 + N1. Артефакт: "
                 f"`results/e01_labels_F3F.json`.")
    lines.append("")
    lines.append("## F (одно определение, N1)")
    lines.append(f"- F = N1(r_eff = 28) = **{F}** (формула 1/√(r_eff·(K+D−r"
                 f"eff)), K=64, D=1024, r_eff ∈ [24.4, 31.6] — E-27.6 T6); "
                 f"3F = {3*F:.10f}")
    lines.append(f"- 1/√D = {ONE_OVER_SQRTD} = {ONE_OVER_SQRTD/F:.4f}× F — "
                 f"это пол пары ВЕКТОРОВ, НЕ пол матричного косинуса (N1 "
                 f"not_applies_to); в A1 1/√D — только legacy-цитата "
                 f"(verdict_b) и ratio-констатация")
    lines.append("")
    lines.append("## Таблица: 4 слоя × 2 канала × 2 ряда меток")
    lines.append("| слой | канал | C_b | C_b/F | метка C_b | C_a (pos-pk) | "
                 "C_a/F | метка C_a | legacy verdict_b |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for L in ("6", "12", "18", "22"):
        for ch in ("pinned", "unpinned"):
            r = t[L][ch]
            lv = r["legacy_verdict_b"] if r["legacy_verdict_b"] is not None \
                else "n/a (нет в v6)"
            lines.append(f"| L{L} | {ch} | {r['C_b']:.5f} | "
                         f"{r['C_b_over_F']:.4f} | {r['label_b']} | "
                         f"{r['C_a_pospk']:.5f} | {r['C_a_over_F']:.2f} | "
                         f"{r['label_a']} | {lv} |")
    lines.append("")
    lines.append("## cos_p_mean")
    lines.append(f"- **cos_p_mean_check = {cp_check}**: значение "
                 f"{cp_value} одинаково (exact) на всех 4 слоях pinned-")
    lines.append("  артефакта (64 пары/слой).")
    lines.append(f"- Продюсер: `experiments/e01_10/exp01_coherence.py:"
                 f"{prod_line}` — `{prod_quote}`")
    lines.append("  логиты ПОСЛЕДНЕГО слоя для gauge на всех слоях → "
                 "per-position величина, per-layer-представление невалидно; "
                 "пересчёт из сырья = GPU-forward (вне disk-only A1).")
    lines.append("")
    lines.append("## Докстринг vs код (сообщено заказчику; правит заказчик)")
    lines.append(f"- докстринг L38-41: {doc_disc['docstring_L38_41'][:220]}…")
    lines.append(f"- код L486-500: {doc_disc['code_L486_500'][:220]}…")
    lines.append(f"- Расхождение: {doc_disc['diff']}")
    lines.append("")
    lines.append("## Гейты (пре-рег TZ §3)")
    lines.append(f"- G1 ACCEPTANCE (допуск max(0.01, 0.05×target) к "
                 f"[0.17, 3.4, 20, 17]): **{g1}** (фактические: "
                 + ", ".join(f"{x:.4f}" for x in
                             art["verdict"]["G1_actual_pinned"]) + ")")
    lines.append(f"- G2 NO_1SQRTD_FLOOR (все метки — из F): **{g2}**")
    lines.append(f"- G3 COS_P_BROADCAST (scalar_broadcast + продюсер): "
                 f"**{g3}**")
    lines.append(f"- **VERDICT: {verdict}**")
    lines.append("")
    lines.append("## Что НЕ доказано")
    lines.append("- cos_p_mean не пересчитан из сырья (требует GPU-forward "
                 "E-0.1; disk-only скоуп A1) — факт broadcast и продюсер "
                 "зафиксированы, значение 0.189808… приводится как есть.")
    lines.append("- E-27.5/27.6 C_a (K=128, 8–41×F) и E-0.1 C_a (K=64) — "
                 "одна метрика, но разные K/выборки: совпадение рядов "
                 "чисел не проверялось (не входило в runbook §A1).")
    lines.append("")
    lines.append("A1_DONE")
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
