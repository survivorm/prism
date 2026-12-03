"""AT8_6-feas — disk-only реанализ стора машиной r1.1 (генераций НЕ делает).

Зачем: REVIEW R1 (#1, #2, #4, #8) показал, что скоринг r1 был слеп к уравнениям с
единицами/LaTeX, не давал позиции для план-ошибок и не гардил усечение числа на конце
недоверенного хвоста. Стор (results/AT8/AT8_6_feas.json, scorer r1) — единственный
источник данных и НЕ перепускается: все тексты генераций лежат в артефакте, поэтому
вердикты разведки пересчитываются кодом r1.1 здесь (правило 10 AGENTS: машина
версионируется, оба набора чисел остаётся опубликованным).

Что считается заново:
  * таксономия (arith_slip / plan_error / no_answer) через новый матчер + trust_tail;
  * позиция вставки `pos_rule` (bad_eq / before_answer / end_of_text);
  * видимость уравнений (r1.1) и сколько из тех же мест видел regex r1 (LEGACY_EQ_RE);
  * устойчивость ПОЗИЦИИ по сэмплам (n_same_pos) и «годность задачи для вставки»;
  * correct_kind (явный ответ vs fallback) + inter_eq_gold (ловушка ITEMS[24]);
  * novel_operands — диагностика «числа неоткуда» + проверка, не срабатывает ли на верных.

Маркер: AT8_6_RESCORE_DONE. Запуск: .venv/bin/python experiments/at8/at8_6_rescore.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from at8_6_feas import (  # noqa: E402
    STORE, classify, eq_visibility, error_position, gold_of, inter_eq_gold, is_usable,
    n_steps, novel_operands, position_key,
)
from tools.artifact_io import dump_json_atomic as dja  # noqa: E402

OUT = os.path.join(ROOT, "results", "AT8", "AT8_6_feas_rescored.json")
# регексп машины r1 — держим ровно здесь, чтобы «что видел старый прибор» было
# пересчитано, а не рассказано (в основной скрипт он не нужен и был бы мёртвым кодом)
LEGACY_EQ_RE = re.compile(r"(-?\d+(?:\s*[-+*/]\s*-?\d+)+)\s*=\s*(-?\d+)")


def rescore(rec: dict) -> dict:
    """Одна запись стора → новый вектор признаков (стор не трогаем, только читаем)."""
    out, trust = rec["out"], bool(rec["stopped_at_answer"])
    ans, cls, via = classify(out, rec["gold"], trust)
    rule, off, ref = error_position(out, trust)
    ns, ne = eq_visibility(out)
    new = {"ans": ans, "cls": cls, "via": via, "ok": ans == rec["gold"],
           "pos_rule": rule, "pos_char": off,
           "n_steps": n_steps(rec["gold_expr"]),
           "inter_eq_gold": inter_eq_gold(rec["gold_expr"], rec["gold"]),
           "correct_kind": ("explicit" if via.startswith("answer-statement")
                            else "fallback" if via.startswith("last-correct-eq") else "none"),
           "eq_line": ns, "eq_read": ne,
           "eq_line_legacy_read": 0,
           "n_novel_operand": len(novel_operands(rec["q"], out, trust))}
    # сколько из тех же «=»-мест видел regex r1 (только для отчёта о слепоте прибора)
    new["eq_line_legacy_read"] = sum(1 for ln in out.split("\n")
                                     if "=" in ln and LEGACY_EQ_RE.search(ln))
    if "samples" in rec:
        pos = [position_key(v["out"], bool(v["stopped_at_answer"])) for v in rec["samples"]]
        new["pos_key"] = position_key(out, trust)
        new["n_same_pos"] = sum(1 for x in pos if x == new["pos_key"])
        new["n_samples"] = len(pos)
    return new


def main() -> int:
    t0 = time.time()
    art = json.load(open(STORE))
    recs = art["records"]
    # провенанс: стор обязан быть тем самым, и gold — перепроверен, а не принят на веру
    for r in recs:
        assert gold_of(r["gold_expr"]) == r["gold"], (r["i"], r["gold_expr"])
    n_usable = []
    diffs = []
    for r in recs:
        new = rescore(r)
        r["_new"] = new
        if new["cls"] != r["cls"] or new["ans"] != r["ans"]:
            diffs.append({"i": r["i"], "gold": r["gold"],
                          "r1": {"ans": r["ans"], "cls": r["cls"], "via": r["via"][:40]},
                          "r11": {"ans": new["ans"], "cls": new["cls"], "via": new["via"][:40]}})
        if r["cls"] != "correct":
            n_usable.append({"i": r["i"], "cls_new": new["cls"], "pos_rule": new["pos_rule"],
                             "pos_key": list(new.get("pos_key", [])),
                             "n_ok_samples": r.get("n_ok_samples"),
                             "n_same_pos": new.get("n_same_pos"),
                             "n_samples": new.get("n_samples", 0)})
    wrong_new = [r for r in recs if r["_new"]["cls"] != "correct"]
    # годность для вставки: greedy ошибается, ни один сэмпл не спасает, позиция консистентна
    # (определение — одна функция в at8_6_feas.is_usable, не копия правила)
    usable = [u for u in n_usable
              if is_usable(u["n_ok_samples"], u["n_same_pos"], u["n_samples"])]
    out = {
        "kind": "AT8_6_feas_rescored",
        "note": "disk-only реанализ стора машиной r1.1; генераций нет; стор не менялся",
        "store": os.path.relpath(STORE, ROOT),
        "store_script_sha256": art["script_sha256"], "store_revision": art["revision"],
        "scorer_from": "r1", "scorer_to": "r1.1",
        "rescore_script_sha256": hashlib.sha256(
            open(os.path.abspath(__file__), "rb").read()).hexdigest(),
        "n_items": len(recs),
        "acc_greedy_r1": art["summary"]["acc_greedy"],
        "acc_greedy_r11": round(sum(r["_new"]["ok"] for r in recs) / len(recs), 4),
        "taxonomy_r1": art["summary"]["taxonomy"],
        "changed_records": diffs,
        "localizable_r1": {"by_rule": art["summary"]["localizable_by_rule"],
                           "n_wrong": art["summary"]["n_wrong"]},
        "localizable_r11": {
            "arith": sum(1 for r in wrong_new if r["_new"]["pos_rule"] == "bad_eq"),
            "plan": sum(1 for r in wrong_new if r["_new"]["pos_rule"] == "before_answer"),
            "end_of_text": sum(1 for r in wrong_new if r["_new"]["pos_rule"] == "end_of_text"),
            "n_wrong": len(wrong_new)},
        "eq_visibility_r11": [sum(r["_new"]["eq_line"] for r in recs),
                              sum(r["_new"]["eq_read"] for r in recs)],
        "eq_visibility_r1": [sum(r["_new"]["eq_line"] for r in recs),
                             sum(r["_new"]["eq_line_legacy_read"] for r in recs)],
        "novel_operands": {"on_correct": sum(r["_new"]["n_novel_operand"] for r in recs
                                             if r["_new"]["ok"]),
                           "on_wrong": sum(r["_new"]["n_novel_operand"] for r in recs
                                           if not r["_new"]["ok"])},
        "n_steps_dist": {k: sum(1 for r in recs if r["_new"]["n_steps"] == k) for k in (1, 2, 3)},
        "i_inter_eq_gold": [r["i"] for r in recs if r["_new"]["inter_eq_gold"]],
        "correct_kind": {k: sum(1 for r in recs if r["_new"]["cls"] == "correct"
                                and r["_new"]["correct_kind"] == k)
                         for k in ("explicit", "fallback")},
        "n_correct_fallback_inter_eq_gold": sum(
            1 for r in recs if r["_new"]["cls"] == "correct"
            and r["_new"]["correct_kind"] == "fallback" and r["_new"]["inter_eq_gold"]),
        "wrong_records_r11": n_usable,
        "usable_for_insertion": [u["i"] for u in usable],
        "n_usable_for_insertion": len(usable),
        "wall_s": round(time.time() - t0, 2),
    }
    out["taxonomy_r11"] = {c: sum(1 for r in recs if r["_new"]["cls"] == c)
                           for c in ("correct", "arith_slip", "plan_error", "no_answer")}
    for r in recs:  # временные поля в артефакт не пишутся
        r.pop("_new", None)
    dja(out, OUT)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("wrong_records_r11",)}, ensure_ascii=False, indent=1)[:2600])
    print("AT8_6_RESCORE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
