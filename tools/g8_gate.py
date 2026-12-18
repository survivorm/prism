#!/usr/bin/env python3
"""G8 гейт «числа в документах» (G8_GATE_R1) — тонкая обвязка report-only.

Читает docs/*.md + docs/dynamic/*.md, зовёт prism/docs_number_gate.py, пишет артефакт
results/E16s/g8_gate_r1.json (tools/artifact_io.dump_json_atomic, allow_nan=False).
Ничего не блокируем: режим report-only, спор по ТЗ закрывается замером (см. docs/dynamic/G8_GATE_R1.md).
flock / mem-гейт / трекинг даёт run_one.sh:
  setsid nohup ./run_one.sh g8_gate_r1 ".venv/bin/python tools/g8_gate.py" > /tmp/g8_gate_launch.log 2>&1 < /dev/null &
"""
import glob
import hashlib
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import artifact_io
from prism.infra import docs_number_gate as gate

OUT = REPO / "results/E16s/g8_gate_r1.json"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    gate.selftest()  # known-answer + мутационная пара — до данных
    # Золотой тест (ШАГ 2) — до полного прогона: побитовое совпадение с doc_cross
    # опубликованного артефакта (245/233/2 флага). Не совпало — падаем до больших затрат.
    import json as _json
    pub = _json.load(open(REPO / "results/E16s/sb8_alpha_report.json", encoding="utf-8"))["doc_cross"]
    g = gate.scan_paths(["docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_DISPOSITION_R1.md",
                         "docs/dynamic/ALPHA_SEMANTICS_CODE_ART_DISPOSITION_R1.md",
                         "docs/TZ_E16S_SB8_ABSBENCH.md"], str(REPO))
    assert (g["n_numeric_lines"], g["n_uncited"]) == (pub["n_numeric_lines"], pub["n_uncited"]), \
        f"GOLDEN_FAIL n_lines/n_uncited: {(g['n_numeric_lines'], g['n_uncited'])} vs {pub}"
    got_flags = [{"class": f.class_, "doc": f.doc, "line": f.line, "lit": f.lit, "vals": f.vals}
                 for f in g["flags"]]
    assert got_flags == pub["flags"], f"GOLDEN_FAIL flags: {got_flags} vs {pub['flags']}"
    print("GOLDEN_OK")

    art = gate.load_artifact(str(REPO))
    paths = sorted(glob.glob(str(REPO / "docs" / "*.md"))) + \
        sorted(glob.glob(str(REPO / "docs" / "dynamic" / "*.md")))
    rels = [Path(p).relative_to(REPO).as_posix() for p in paths]

    summ = gate.scan_paths(rels, str(REPO))

    # разбивка: по ОДНОЙ записи на строку; UNCITED — все литералы строки + подсказки,
    # флаговые строки — класс из гейта.
    breakdown = []
    by_class = Counter()
    by_hint_line = Counter()      # строка UNCITED, где подсказка сработала хотя бы на одном литерале
    by_hint_lit = Counter()       # пара (литерал, подсказка)
    uncited_with_any_hint = 0
    for rel in rels:
        text = (Path(REPO) / rel).read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            is_num, uncited, fs = gate.scan_line(art, rel, i, line)
            if not is_num:
                continue
            if uncited:
                lits = gate.NUM_RE.findall(line)
                hints_by_lit = {}
                line_hints = set()
                for lit in lits:
                    f = gate.Finding(doc=rel, line=i, lit=lit, class_="UNCITED",
                                     vals=[], line_text=line)
                    hs = gate.hints_for(f)
                    hints_by_lit[lit] = hs
                    line_hints.update(hs)
                if line_hints:  # строка считается один раз на подсказку, а не на литерал
                    uncited_with_any_hint += 1
                    for h in line_hints:
                        by_hint_line[h] += 1
                for lit, hs in hints_by_lit.items():
                    for h in set(hs):   # по пара (литерал, подсказка)
                        by_hint_lit[h] += 1
                by_class["UNCITED"] += 1
                # подсказки в breakdown — union по строке (git-гейт репо: артефакт >10MB не принимается)
                breakdown.append({"doc": rel, "line": i, "class": "UNCITED",
                                  "lits": lits,
                                  "hints": sorted(set(h for hs in hints_by_lit.values() for h in hs))})
            else:
                for f in fs:
                    by_class[f.class_] += 1
                    hints = gate.hints_for(f)
                    for h in set(hints):
                        by_hint_lit[h] += 1
                    breakdown.append({"doc": f.doc, "line": f.line, "class": f.class_,
                                      "lits": [f.lit], "vals": f.vals, "hints": {f.lit: hints}})

    n_uncited = summ["n_uncited"]
    obj = {
        "meta": {
            "script": "tools/g8_gate.py",
            "script_sha": sha256_file(Path(__file__).resolve()),
            "module": "prism/infra/docs_number_gate.py",
            "module_sha": sha256_file(REPO / "prism" / "infra" / "docs_number_gate.py"),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                                         capture_output=True, text=True).stdout.strip(),
            "artifact_ref": gate.DEFAULT_ARTIFACT,
            "artifact_ref_sha": sha256_file(REPO / gate.DEFAULT_ARTIFACT),
            "mode": "report-only",
            "constants": {"NEAR_REL": gate.NEAR_REL, "REL_MATCH": gate.REL_MATCH,
                          "REL_INFO": gate.REL_INFO, "HALF_ULP": gate.HALF_ULP},
            "predicates": list(gate.PREDICATES),
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "honesty": ("сверка числовых литералов документов со значениями артефакта; "
                        "объект/предикат утверждения не проверяются — внешний ревью"),
        },
        "summary": {
            "n_docs": len(rels),
            "n_numeric_lines": summ["n_numeric_lines"],
            "n_uncited": n_uncited,
            "flags": [{"class": f.class_, "doc": f.doc, "line": f.line,
                       "lit": f.lit, "vals": f.vals} for f in summ["flags"]],
            "uncited_with_any_hint": uncited_with_any_hint,
            "uncited_with_any_hint_share": uncited_with_any_hint / max(n_uncited, 1),
            "uncited_share_of_numeric_lines": n_uncited / max(summ["n_numeric_lines"], 1),
        },
        "by_class": dict(by_class),
        "by_hint_lines": dict(by_hint_line),
        "by_hint_literals": dict(by_hint_lit),
        "breakdown": breakdown,
        "docs": rels,
    }
    artifact_io.dump_json_atomic(obj, OUT)
    print(f"[g8_gate] docs={len(rels)} numeric_lines={summ['n_numeric_lines']} "
          f"uncited={n_uncited} flags={len(summ['flags'])}")
    print(f"[g8_gate] by_class={dict(by_class)}")
    print(f"[g8_gate] by_hint_lines={dict(by_hint_line)}")
    print(f"[g8_gate] uncited_with_any_hint={uncited_with_any_hint} "
          f"({uncited_with_any_hint / max(n_uncited, 1):.3f} of uncited)")
    print(f"[g8_gate] out={OUT}")
    print("G8_GATE_RUN_DONE")


if __name__ == "__main__":
    main()
