"""AT8_7-feas — disk-only реанализ стора машиной r1.2 (генераций НЕ делает).

Машины (правило 10: стор — единственный источник, не перепускается; все версии
опубликованы числами):
  r1.1 (REVIEW R1) — матчер единиц/LaTeX, позиция before_answer, гард усечения,
       correct_kind + inter_eq_gold, страты, устойчивость позиции →
       results/AT8/AT8_7_feas_rescored.json (закоммичен, машина bbfbc2a9…).
  r1.2 (AUDIT R2 MAJOR-1) — цепочечный разбор уравнений:
       «5 * 12 - 18 = 60 - 18 = 42» читается как цепочка выражений, а не как звено
       «…= 60» (ложный bad_eq на верной записи i=19); матч в $…$-регионе с переменной
       запрещён (i=29: хвост «2 + 6 - 20» из «$x/2 + 6 - 20 = 20$»); arith_slip —
       внутренне несогласованная цепочка (i=9: 31 ≠ 20). Оба вектора (первое звено
       r1.1 / цепочка r1.2) публикуются в этом артефакте.

Провенанс (AUDIT R2 MAJOR-2): канонный лог лежит в репо
(logs/AT8/AT8_7_feas_canon_r1.log, md5 cfcfc993…), здесь он привязан к артефакту
и сверен построчно со стором (32 строки [greedy i]: gold/ans/cls).

(03.12 переименовано с AT8_6: имя AT8_6 занято T8.4 = LoRA-лестницей.)

Маркер: AT8_7_RESCORE_R12_DONE.
Запуск: .venv/bin/python experiments/at8/at8_7_rescore.py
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

from at8_7_feas import (  # noqa: E402
    STORE, chain_stats, classify, classify_chain, error_position, error_position_chain,
    eq_visibility, gold_of, inter_eq_gold, is_usable, n_steps, novel_operands,
    position_key, position_key_chain,
)
from tools.artifact_io import dump_json_atomic as dja  # noqa: E402

OUT = os.path.join(ROOT, "results", "AT8", "AT8_7_feas_rescored_r12.json")
R11_RESCORED = os.path.join(ROOT, "results", "AT8", "AT8_7_feas_rescored.json")
CANON_LOG = os.path.join(ROOT, "logs", "AT8", "AT8_7_feas_canon_r1.log")
# регексп машины r1 — держим ровно здесь, чтобы «что видел старый прибор» было
# пересчитано, а не рассказано (в основной скрипт он не нужен и был бы мёртвым кодом)
LEGACY_EQ_RE = re.compile(r"(-?\d+(?:\s*[-+*/]\s*-?\d+)+)\s*=\s*(-?\d+)")


def rescore_r11(rec: dict) -> dict:
    """Одна запись стора → вектор признаков машины r1.1 (стор не трогаем, только читаем)."""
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


def rescore_r12(rec: dict) -> dict:
    """Та же запись → вектор машины r1.2 (цепочный разбор, AUDIT R2 MAJOR-1)."""
    out, trust = rec["out"], bool(rec["stopped_at_answer"])
    ans, cls, via = classify_chain(out, rec["gold"], trust)
    rule, off, ref = error_position_chain(out, trust)
    nc, ni = chain_stats(out, trust)
    new = {"ans": ans, "cls": cls, "via": via, "ok": ans == rec["gold"],
           "pos_rule": rule, "pos_char": off,
           "n_chains": nc, "n_chain_inconsistent": ni,
           # AUDIT R2: «ветка bad_eq на каноне даёт 2 срабатывания, оба на верных
           # записях (истинных 0)» — под цепочным правилом это число обязано быть 0
           "bad_chain_on_correct": bool(ans == rec["gold"] and rule == "bad_chain")}
    if "samples" in rec:
        pos = [position_key_chain(v["out"], bool(v["stopped_at_answer"]))
               for v in rec["samples"]]
        new["pos_key"] = position_key_chain(out, trust)
        new["n_same_pos"] = sum(1 for x in pos if x == new["pos_key"])
        new["n_samples"] = len(pos)
    return new


def canon_log_check(art: dict, recs: list) -> dict:
    """Привязка канонного лога к артефакту (AUDIT R2 MAJOR-2): md5 + построчная
    сверка 32 строк [greedy i] со стором. Fail-loud: лог обязан совпасть со стором
    по (i, gold, ans, cls) на каждой строке."""
    md5 = hashlib.md5(open(CANON_LOG, "rb").read()).hexdigest()  # noqa: S324
    glines = [line for line in open(CANON_LOG).read().splitlines() if line.startswith("[greedy ")]
    assert len(glines) == len(recs), \
        f"строк [greedy] в логе {len(glines)} != {len(recs)} записей стора"
    n_bad = 0
    for r, line in zip(recs, glines, strict=True):
        m = re.match(r"\[greedy\s+(\d+)\] gold=\s*(\d+)\s+ans=(\S+)\s+(\S+)", line)
        assert m is not None, f"строка лога не разбирается: {line!r}"
        i, g, a, c = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        ok = (i == r["i"] and g == r["gold"]
              and a == str(r["ans"]) and c == r["cls"])
        if not ok:
            n_bad += 1
            print(f"  mismatch i={i}: log ({g}, {a}, {c}) vs store "
                  f"({r['gold']}, {r['ans']}, {r['cls']})")
    assert n_bad == 0, f"лог канона расходится со стором: {n_bad} строк"
    return {"path": os.path.relpath(CANON_LOG, ROOT), "md5": md5,
            "greedy_lines": len(glines), "mismatches_vs_store": 0}


def vector_summary(recs: list, key: str, rule_names: tuple) -> dict:
    """Сводка одного вектора признаков по стору (общее для r1.1/r1.2)."""
    wrong = [r for r in recs if r[key]["cls"] != "correct"]
    usable = [r["i"] for r in wrong
              if is_usable(r.get("n_ok_samples"), r[key].get("n_same_pos"),
                           r[key].get("n_samples", 0))]
    bad_on_correct = [r["i"] for r in recs
                      if r[key]["cls"] == "correct" and r[key]["pos_rule"].startswith("bad_")]
    return {
        "acc_greedy": round(sum(r[key]["ok"] for r in recs) / len(recs), 4),
        "taxonomy": {c: sum(1 for r in recs if r[key]["cls"] == c)
                     for c in ("correct", "arith_slip", "plan_error", "no_answer")},
        "n_wrong": len(wrong),
        "localizable": {k: sum(1 for r in wrong if r[key]["pos_rule"] == k)
                        for k in rule_names},
        "bad_on_correct": bad_on_correct,
        "usable_for_insertion": usable,
        "n_usable_for_insertion": len(usable),
        "wrong_records": [{"i": r["i"], "cls": r[key]["cls"],
                           "pos_rule": r[key]["pos_rule"],
                           "pos_key": list(r[key].get("pos_key", [])),
                           "n_ok_samples": r.get("n_ok_samples"),
                           "n_same_pos": r[key].get("n_same_pos")}
                          for r in wrong],
    }


def main() -> int:
    t0 = time.time()
    art = json.load(open(STORE))
    recs = art["records"]
    # провенанс: стор обязан быть тем самым, и gold — перепроверен, а не принят на веру
    assert art["script_sha256"].startswith("b79c1b30"), "стор не канонический (r1)"
    for r in recs:
        assert gold_of(r["gold_expr"]) == r["gold"], (r["i"], r["gold_expr"])
    for r in recs:
        r["_v11"] = rescore_r11(r)
        r["_v12"] = rescore_r12(r)

    # воспроизводимость машины r1.1: ключевые поля обязаны совпасть с закоммиченным
    # реанализом r1.1 (машина не дрейфует между ревизиями)
    r11c = json.load(open(R11_RESCORED))
    s11 = vector_summary(recs, "_v11", ("bad_eq", "before_answer", "end_of_text"))
    for field, cur in (("acc_greedy_r11", s11["acc_greedy"]),
                       ("taxonomy_r11", s11["taxonomy"]),
                       ("usable_for_insertion", s11["usable_for_insertion"])):
        assert cur == r11c[field], f"машина r1.1 дрейфует: {field}: {cur} != {r11c[field]}"

    s12 = vector_summary(recs, "_v12", ("bad_chain", "before_answer", "end_of_text"))
    changed = [{"i": r["i"],
                "r11": {"ans": r["_v11"]["ans"], "cls": r["_v11"]["cls"]},
                "r12": {"ans": r["_v12"]["ans"], "cls": r["_v12"]["cls"]}}
               for r in recs if r["_v11"]["cls"] != r["_v12"]["cls"]]

    out = {
        "kind": "AT8_7_feas_rescored_r12",
        "note": "disk-only реанализ стора машиной r1.2 (цепочный разбор); генераций нет; "
                "стор не менялся; ОБА вектора (r1.1 / r1.2) опубликованы — правило 10",
        "store": os.path.relpath(STORE, ROOT),
        "store_script_sha256": art["script_sha256"], "store_revision": art["revision"],
        "scorer_from": "r1.1", "scorer_to": "r1.2",
        "rescore_script_sha256": hashlib.sha256(
            open(os.path.abspath(__file__), "rb").read()).hexdigest(),
        "n_items": len(recs),
        "seed_rule": art["seed_rule"],
        "canon_log": canon_log_check(art, recs),
        "r11_vector": {
            "acc_greedy": s11["acc_greedy"], "taxonomy": s11["taxonomy"],
            "n_wrong": s11["n_wrong"], "localizable": s11["localizable"],
            "bad_on_correct": s11["bad_on_correct"],
            "usable_for_insertion": s11["usable_for_insertion"],
            "eq_visibility": [sum(r["_v11"]["eq_line"] for r in recs),
                              sum(r["_v11"]["eq_read"] for r in recs)],
            "wrong_records": s11["wrong_records"],
            "reproduces_committed_r11": True,
        },
        "r12_vector": {
            "acc_greedy": s12["acc_greedy"], "taxonomy": s12["taxonomy"],
            "n_wrong": s12["n_wrong"], "localizable": s12["localizable"],
            "bad_on_correct": s12["bad_on_correct"],
            "usable_for_insertion": s12["usable_for_insertion"],
            "n_chains": sum(r["_v12"]["n_chains"] for r in recs),
            "n_chain_inconsistent": sum(r["_v12"]["n_chain_inconsistent"] for r in recs),
            "chain_per_record": {str(r["i"]): [r["_v12"]["n_chains"],
                                               r["_v12"]["n_chain_inconsistent"]]
                                 for r in recs},
            "wrong_records": s12["wrong_records"],
        },
        "changed_r11_to_r12": changed,
        "eq_visibility_r11": [sum(r["_v11"]["eq_line"] for r in recs),
                              sum(r["_v11"]["eq_read"] for r in recs)],
        "eq_visibility_r1": [sum(r["_v11"]["eq_line"] for r in recs),
                             sum(r["_v11"]["eq_line_legacy_read"] for r in recs)],
        "n_steps_dist": {k: sum(1 for r in recs if r["_v11"]["n_steps"] == k)
                         for k in (1, 2, 3)},
        "i_inter_eq_gold": [r["i"] for r in recs if r["_v11"]["inter_eq_gold"]],
        "wall_s": round(time.time() - t0, 2),
    }
    for r in recs:  # временные поля в артефакт не пишутся
        r.pop("_v11", None)
        r.pop("_v12", None)
    dja(out, OUT)
    print(json.dumps({"r11": out["r11_vector"]["taxonomy"],
                      "r12": out["r12_vector"]["taxonomy"],
                      "r12_bad_on_correct": out["r12_vector"]["bad_on_correct"],
                      "r11_bad_on_correct": out["r11_vector"]["bad_on_correct"],
                      "changed": out["changed_r11_to_r12"],
                      "n_chains": out["r12_vector"]["n_chains"],
                      "n_chain_inconsistent": out["r12_vector"]["n_chain_inconsistent"],
                      "canon_log": out["canon_log"]}, ensure_ascii=False, indent=1))
    print("AT8_7_RESCORE_R12_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
