#!/usr/bin/env python3
"""AT0_15 — само-тест машины: (A) каждая ветка V1–V4 исполняется на синтетике,
(B) артефакт r1b пересчитывается С ДИСКА (AUC, prec@q, stab) и сверяется с записанными числами.

Зачем (AGENTS п.2 + R10 внешнего ревью): правило, чью ветку никто не исполнил, — мёртвый код или краш.
Правила §5 ТЗ живут в одной чистой функции `_decide()` машины; здесь она вызывается на сконструированных
входах, по одному случаю на ветку, и результат сверяется с ожидаемой меткой.

Запуск: .venv/bin/python experiments/_audit_checks/at0_15_verdict_selftest.py
Пишет: results/_audit_checks/at0_15_verdict_selftest.json (allow_nan=False), маркер AT0_15_SELFTEST_DONE.
"""
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

SRC = os.path.join(ROOT, "experiments/_audit_checks/at0_15_label_free.py")
ART = os.path.join(ROOT, "results/_audit_checks/at0_15_label_free.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_15_verdict_selftest.json")


def load_machine():
    spec = importlib.util.spec_from_file_location("at0_15_mod", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def layer_entry(base, n, ncorrect, testable, auc, ci_low, p999, ni, prec_ci_low, prec):
    return {"base_acc": base, "n": n, "n_correct": ncorrect, "testable": testable,
            "auc": {"d1": {"obs": auc, "ci_low": ci_low, "ci_high": ci_low + 0.1,
                           "null_perm_p95": 0.51, "null_perm_p999": p999}},
            "risk_coverage": {"0.1": {"score": "d1", "coverage": 0.1, "k": int(0.1 * n),
                                      "prec": prec, "err": 1.0 - prec, "NI": ni,
                                      "ci_low": prec_ci_low, "ci_high": prec_ci_low + 0.1}}}


def stab_entry(auc_stab, ci_low):
    return {"auc_stab": auc_stab, "auc_stab_ci_low": ci_low, "agree_frac": 0.12, "n_agree": 400,
            "p_correct_if_agree": 0.6, "p_correct_if_disagree": 0.01}


def base_layers(auc23=0.803, ci23=0.78, ni=0.9, prec_ci=0.97, prec=0.988, p999=0.557):
    """Полный набор слоёв; варьируются только величины L23 (=L*)."""
    L = {}
    # (base_acc, n, n_correct, testable, AUC, CI_low, p99.9, NI, prec CI_low, prec)
    spec = {6: (0.0022, 4096, 9, False, 0.623, 0.39, 0.69, 0.0, 0.0, 0.007),
            12: (0.0037, 4096, 15, False, 0.685, 0.54, 0.66, 0.0, 0.0, 0.02),
            18: (0.0837, 4096, 343, True, 0.692, 0.658, 0.559, 0.188, 0.215, 0.256),
            19: (0.1055, 4096, 432, True, 0.723, 0.695, 0.548, 0.231, 0.26, 0.312),
            22: (0.3201, 4096, 1311, True, 0.785, 0.762, 0.561, 0.767, 0.746, 0.841),
            23: (0.4922, 4096, 2016, True, auc23, ci23, p999, ni, prec_ci, prec)}
    for L_, v in spec.items():
        L[str(L_)] = layer_entry(*v)
    return L, [6, 12, 18, 19, 22, 23]


def main():
    m = load_machine()
    res = {"experiment": "AT0_15", "machine": "at0_15_selftest", "checks": [], "ok": True,
           "src": SRC, "artifact": ART}

    def check(name, got, want, note=""):
        ok = got == want
        res["checks"].append({"case": name, "got": got, "want": want, "ok": bool(ok), "note": note})
        res["ok"] = res["ok"] and ok
        print(f"{'OK ' if ok else 'FAIL'} {name}: got={got} want={want}", flush=True)

    stab_ok = {"18": stab_entry(0.902, 0.86), "19": stab_entry(0.921, 0.88)}
    stab_weak = {"18": stab_entry(0.55, 0.51), "19": stab_entry(0.52, 0.50)}

    # A1: идеальный расклад → все четыре положительных вердикта
    L, lay = base_layers()
    v, _ = m._decide(L, stab_ok, lay)
    check("A1 V1 READINESS_RANKED", v["V1"], "READINESS_RANKED")
    check("A1 V2 READINESS_SELECTIVE", v["V2"], "READINESS_SELECTIVE")
    check("A1 V3 STABILITY_IS_ENOUGH", v["V3"], "STABILITY_IS_ENOUGH")
    check("A1 V4 CONFIDENCE_APPEARS_WITH_DECISION", v["V4"], "CONFIDENCE_APPEARS_WITH_DECISION")

    # A2: AUC ≥0.75, но CI задевает 0.5 → WEAK (ветка, которую ревью нашло непокрытой)
    L, lay = base_layers(ci23=0.42)
    v, _ = m._decide(L, stab_ok, lay)
    check("A2 V1 READINESS_WEAK", v["V1"], "READINESS_WEAK")

    # A3: AUC < 0.75 → NOT_RANKED
    L, lay = base_layers(auc23=0.70, ci23=0.66)
    v, _ = m._decide(L, stab_ok, lay)
    check("A3 V1 READINESS_NOT_RANKED", v["V1"], "READINESS_NOT_RANKED")

    # A4: AUC ≥0.75, CI>0.5, но ≤ p99.9 → WEAK (третья ветка V1)
    L, lay = base_layers(p999=0.90)
    v, _ = m._decide(L, stab_ok, lay)
    check("A4 V1 floor p99.9 → WEAK", v["V1"], "READINESS_WEAK")

    # A5: V2 — NI 0.2 → MARGINAL; NI −0.1 → NULL
    L, lay = base_layers(ni=0.2)
    v, _ = m._decide(L, stab_ok, lay)
    check("A5 V2 SELECTIVE_MARGINAL", v["V2"], "SELECTIVE_MARGINAL")
    L, lay = base_layers(ni=-0.1)
    v, _ = m._decide(L, stab_ok, lay)
    check("A6 V2 SELECTIVE_NULL", v["V2"], "SELECTIVE_NULL")

    # A7: V3 — стабильность слабая → SCORE_NEEDED
    L, lay = base_layers()
    v, _ = m._decide(L, stab_weak, lay)
    check("A7 V3 SCORE_NEEDED", v["V3"], "SCORE_NEEDED")

    # A8: V3 — нет слоя 23 → NOT_TESTABLE
    L, lay = base_layers()
    v, _ = m._decide(L, {}, lay)
    check("A8 V3 NOT_TESTABLE (no L23)", v["V3"], "NOT_TESTABLE")

    # A9: V4 — AUC(18) ≤ p99.9 → NOT_RANKED
    L, lay = base_layers()
    L["18"] = layer_entry(0.0837, 4096, 343, True, 0.50, 0.45, 0.60, 0.0, 0.05, 0.09)
    v, _ = m._decide(L, stab_ok, lay)
    check("A9 V4 CONFIDENCE_NOT_RANKED", v["V4"], "CONFIDENCE_NOT_RANKED")

    # A10: V4 — AUC(18) > p99.9, но Spearman < 0.9 (AUC не следует за base) → DECOUPLED
    L, lay = base_layers()
    L["22"] = layer_entry(0.3201, 4096, 1311, True, 0.20, 0.18, 0.561, 0.0, 0.0, 0.32)
    v, _ = m._decide(L, stab_ok, lay)
    check("A10 V4 CONFIDENCE_DECOUPLED", v["V4"], "CONFIDENCE_DECOUPLED")

    # A11: V4 — меньше 3 тестируемых слоёв → NOT_TESTABLE
    L, lay = base_layers()
    for k in ("19", "22"):
        L[k]["testable"] = False
    v, _ = m._decide(L, stab_ok, lay)
    check("A11 V4 NOT_TESTABLE (<3 testable)", v["V4"], "NOT_TESTABLE")

    # A12: NOT_TESTABLE по n_correct (L* не тестируем) → V1/V2 NOT_TESTABLE
    L, lay = base_layers()
    L["23"]["testable"] = False
    v, _ = m._decide(L, stab_ok, lay)
    check("A12 V1/V2 NOT_TESTABLE (L* untestable)", (v["V1"], v["V2"]),
          ("NOT_TESTABLE", "NOT_TESTABLE"))

    # ---- дополнительные ветки, найденные ревью (R5): раньше не исполнялись
    # A13: V1 obs=None при testable=True → NOT_TESTABLE
    L, lay = base_layers()
    L["23"]["auc"]["d1"]["obs"] = None
    v, _ = m._decide(L, stab_ok, lay)
    check("A13 V1 NOT_TESTABLE (obs=None)", v["V1"], "NOT_TESTABLE")

    # A14: V2 NI=None → NOT_TESTABLE
    L, lay = base_layers()
    L["23"]["risk_coverage"]["0.1"]["NI"] = None
    v, _ = m._decide(L, stab_ok, lay)
    check("A14 V2 NOT_TESTABLE (NI=None)", v["V2"], "NOT_TESTABLE")

    # A15: V3 есть ключ stab, но слой нет-тестируем → NOT_TESTABLE
    L, lay = base_layers()
    L["18"]["testable"] = False
    v, _ = m._decide(L, stab_ok, lay)
    check("A15 V3 NOT_TESTABLE (layer untestable)", v["V3"], "NOT_TESTABLE")

    # A16: V3 смешанный — 18 ENOUGH, 19 NOT_ENOUGH → SCORE_NEEDED
    L, lay = base_layers()
    v, _ = m._decide(L, {"18": stab_entry(0.902, 0.86), "19": stab_entry(0.60, 0.55)}, lay)
    check("A16 V3 смешанный → SCORE_NEEDED", v["V3"], "SCORE_NEEDED")

    # A17: V4 ≥3 тестируемых, но AUC=None → NOT_TESTABLE
    L, lay = base_layers()
    L["18"]["auc"]["d1"]["obs"] = None
    v, _ = m._decide(L, stab_ok, lay)
    check("A17 V4 NOT_TESTABLE (auc=None)", v["V4"], "NOT_TESTABLE")

    # A18: пустой список слоёв → Lstar=None, всё NOT_TESTABLE, без краша
    v, _ = m._decide({}, {}, [])
    check("A18 пустой вход", (v["V1"], v["V2"], v["V4"]), ("NOT_TESTABLE",) * 3)

    # ---------- B: пересчёт артефакта С ДИСКА ----------
    if os.path.exists(ART):
        d = json.load(open(ART))
        res["artifact_sha256_note"] = "числа сверяются по полям артефакта, прогон не нужен"
        worst_auc = 0.0
        for Ls, p in d["per_layer"].items():
            raw = p["raw"]
            d1 = np.asarray(raw["d1"], dtype=np.float64).reshape(-1)
            c = np.asarray(raw["c"], dtype=bool).reshape(-1)
            a = m._auc(d1, c)
            if a is not None and p["auc"]["d1"]["obs"] is not None:
                worst_auc = max(worst_auc, abs(a - p["auc"]["d1"]["obs"]))
            # prec@0.10 с диска (без тай-брейка rng: детерминированный argsort)
            k = int(round(0.10 * c.size))
            p10 = float(np.mean(c[np.argsort(-d1, kind="mergesort")[:k]]))
            got = p["risk_coverage"]["0.1"]["prec"]
            worst_auc = max(worst_auc, abs(p10 - got) if got is not None else 0.0)
        res["reanalysis_max_abs_diff"] = float(worst_auc)
        check("B1 AUC+prec@10 с диска", worst_auc < 1e-9, True,
              f"max|Δ|={worst_auc:.3e} по {len(d['per_layer'])} слоям")
        # стабильность из raw.a1
        if "23" in d["per_layer"]:
            a23 = np.asarray(d["per_layer"]["23"]["raw"]["a1"]).reshape(-1)
            worst_st = 0.0
            for Ls, st in d.get("stability", {}).items():
                al = np.asarray(d["per_layer"][Ls]["raw"]["a1"]).reshape(-1)
                c = np.asarray(d["per_layer"][Ls]["raw"]["c"], dtype=bool).reshape(-1)
                a = m._auc((al == a23).astype(np.float64), c)
                if a is not None and st["auc_stab"] is not None:
                    worst_st = max(worst_st, abs(a - st["auc_stab"]))
            res["stab_reanalysis_max_abs_diff"] = float(worst_st)
            check("B2 AUC(stab) из raw.a1", worst_st < 1e-9, True, f"max|Δ|={worst_st:.3e}")
        # правила, исполненные на ПОЛЯХ артефакта, обязаны дать опубликованные вердикты
        v_art, _ = m._decide(d["per_layer"], d.get("stability", {}), d["layers"])
        sub = ("V1", "V2", "V3", "V4")   # сверяются метки, не служебные поля с пояснениями
        check("B3 вердикты из полей артефакта",
              {k: v_art.get(k) for k in sub}, {k: d["verdicts"].get(k) for k in sub})
    else:
        res["ok"] = False
        res["checks"].append({"case": "B0 артефакт отсутствует", "ok": False})

    res["status"] = "ok" if res["ok"] else "FAIL"
    res["marker"] = "AT0_15_SELFTEST_DONE"
    dump_json_atomic(res, OUT)
    print(f"ARTEFAKT: {OUT} ({res['status']})", flush=True)
    print("AT0_15_SELFTEST_DONE" if res["ok"] else "AT0_15_SELFTEST_FAIL")
    if not res["ok"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
