#!/usr/bin/env python3
"""G12: антипаттерны в изменённых скриптах (17.12, Запрос 24).

Норма — docs/RULES_EXPERIMENT.md пункты 16 и 17 (прецеденты 14.12):
  п.16 «Гейт формы не гейтит Ось данных: индекс среза обязан равняться
        подписи» — шаблон `for li, L in enumerate` + `[li,`;
  п.17 «Ноль в знаменателе обязан давать null, а не число» — шаблон
        `max(.*, 1e-` в знаменателях.
Паттерны живут в tools/gate_antipatterns_patterns.json — ДОПОЛНЯЕМЫЙ
список (запрос оператора, Запрос 24): добавить антипаттерн = одна запись
JSON, без правки кода гейта. Запись: {id, name, reason, active} +
детектор `regex` (один паттерн) или `all_of` (список паттернов — хит
когда все совпали в файле). `active: false` — зафиксирован, но не валит.

Скоуп инкрементальный (механика G9, дословно): ТОЛЬКО .py-файлы
experiments/+tools/, изменённые строго ПОСЛЕ ADOPT_DATE (tracked = дата
последнего коммита, его тронувшего; untracked = mtime). Гейт зелёный
сегодня и краснеет на новом/изменённом файле, а не на истории.

Известные нарушения в скоупе — tools/gate_allowlist.txt, запись
`G12<TAB>путь<TAB>links=K<TAB>причина`; links = число совпавших АКТИВНЫХ
паттернов в файле на момент записи (0..N). Рост числа > links =
G12_ALLOWLIST_STALE (RC=1); падение до 0 = ALLOWLIST_UNUSED (RC=1);
0 < число < links = допустимо (частично починили, запись в силе).

Запуск:
    tools/gate_antipatterns.py            # гейт (RC 0/1)
    tools/gate_antipatterns.py --selftest # designed-сценарий (п.11д/п.22)
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_allowlist

ADOPT_DATE = datetime.date(2026, 12, 17)  # дата внедрения G12; скоуп = строго позже
SCOPE_DIRS = ("experiments", "tools")
SKIP_DIRS = ("__pycache__", ".venv")
SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "gate_antipatterns_patterns.json")


def load_spec(path=SPEC_PATH):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    pats = []
    for p in spec.get("patterns", []):
        compiled = {"id": p["id"], "name": p["name"],
                    "reason": p.get("reason", ""),
                    "active": bool(p.get("active", True))}
        if "all_of" in p:
            compiled["all_of"] = [re.compile(r) for r in p["all_of"]]
        else:
            compiled["regex"] = re.compile(p["regex"])
        pats.append(compiled)
    return pats


def file_hits(text, patterns):
    """-> [id] активных паттернов, совпавших в файле."""
    hits = []
    for p in patterns:
        if not p["active"]:
            continue
        if "all_of" in p:
            if all(r.search(text) for r in p["all_of"]):
                hits.append(p["id"])
        elif p["regex"].search(text):
            hits.append(p["id"])
    return hits


def repo_py_files(repo):
    out = []
    for d in SCOPE_DIRS:
        root = os.path.join(repo, d)
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
            for fn in filenames:
                if fn.endswith(".py"):
                    out.append(os.path.relpath(os.path.join(dirpath, fn), repo))
    return sorted(out)


def untracked_py(repo):
    p = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                       capture_output=True, text=True)
    out = set()
    for line in p.stdout.splitlines():
        if not line.startswith("??"):
            continue
        path = line[3:].strip().strip('"')
        full = os.path.join(repo, path)
        if os.path.isdir(full):
            # git сворачивает целые untracked-каталоги в `?? dir/` — обходим (механика G9)
            for dirpath, dirnames, filenames in os.walk(full):
                dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
                for fn in filenames:
                    if fn.endswith(".py"):
                        out.add(os.path.relpath(os.path.join(dirpath, fn), repo))
        elif path.endswith(".py"):
            out.add(path)
    return out


def changed_after_adopt(repo):
    """Tracked-файлы, тронутые коммитами строго после ADOPT_DATE (механика G9)."""
    nxt = ADOPT_DATE + datetime.timedelta(days=1)
    p = subprocess.run(
        ["git", "log", f"--since={nxt.isoformat()}", "--name-only",
         "--pretty=format:", "--", "experiments", "tools"],
        cwd=repo, capture_output=True, text=True)
    return {l.strip() for l in p.stdout.splitlines() if l.strip().endswith(".py")}


def selftest():
    import shutil
    tmp = tempfile.mkdtemp(prefix="g12_selftest_")
    try:
        patterns = load_spec()
        active = [p for p in patterns if p["active"]]
        assert len(active) == 2, f"ожидаю 2 активных паттерна, дано {len(active)}"

        files = {
            "ap1.py": "gain = x / max(d, 1e-30)\n",              # AP1
            "ap2.py": ("for li, L in enumerate(lay_use):\n"
                       "    out[li, k] = stat(store[li])\n"),    # AP2 (both parts)
            "ap2_half.py": "for li, L in enumerate(lay_use):\n"
                           "    out[L, k] = stat(store[L])\n",   # только одна часть => 0
            "clean.py": "for i, v in enumerate(vals):\n"
                        "    print(i, v / (d if d else None))\n",
        }
        results = {}
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(text)
            results[name] = file_hits(text, patterns)
        expected = {"ap1.py": ["AP1"], "ap2.py": ["AP2"],
                    "ap2_half.py": [], "clean.py": []}
        print(f"G12 selftest: синтетические файлы в {tmp}")
        for n in ("ap1.py", "ap2.py", "ap2_half.py", "clean.py"):
            print(f"  {n}: {results[n]} (ожидалось: {expected[n]})")
        if results != expected:
            print("SELFTEST_FAIL: детекторы различают паттерны неверно")
            return 1
        # allowlist-семантика: файл с links=1 не валит при ровно 1 совпадении
        al_path = os.path.join(tmp, "gate_allowlist.txt")
        with open(al_path, "w", encoding="utf-8") as f:
            f.write("G12\tap1.py\tlinks=1\tselftest: известное нарушение\n")
        allow = gate_allowlist.load_for("G12", al_path, require_links=False)
        if "ap1.py" not in allow or allow["ap1.py"].get("links") != 1:
            print("SELFTEST_FAIL: allowlist links=K парсится неверно")
            return 1
        print("G12 selftest: детекторы + allowlist-семантика работают")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_gate(repo="."):
    repo = os.path.abspath(repo)
    patterns = load_spec()
    allow = gate_allowlist.load_for("G12", gate_allowlist.default_path(repo),
                                    require_links=False)
    untracked = untracked_py(repo)
    touched = changed_after_adopt(repo)

    in_scope, violations, allowlisted, debt = [], [], [], []
    for rel in repo_py_files(repo):
        full = os.path.join(repo, rel)
        if rel in untracked:
            in_scope_flag = datetime.date.fromtimestamp(os.path.getmtime(full)) > ADOPT_DATE
        else:
            in_scope_flag = rel in touched
        if not in_scope_flag:
            continue
        in_scope.append(rel)
        with open(full, encoding="utf-8", errors="replace") as f:
            hits = file_hits(f.read(), patterns)
        n = len(hits)
        if rel in allow:
            links = allow[rel].get("links", 0)
            if n > links:
                print(f"G12_ALLOWLIST_STALE {rel}: совпадений {n} > links="
                      f"{links} — allowlist обязан уменьшаться")
                violations.append((rel, hits, "STALE"))
            elif n == 0:
                print(f"ALLOWLIST_UNUSED G12 {rel}: совпадений 0 — запись "
                      f"устарела, allowlist обязан уменьшаться")
                violations.append((rel, hits, "UNUSED"))
            else:
                allowlisted.append((rel, hits))
        elif n:
            violations.append((rel, hits, "VIOLATION"))

    print(f"G12 antipatterns (ADOPT_DATE={ADOPT_DATE.isoformat()}; скоуп = "
          f"изменено строго позже, experiments/+tools/)")
    print(f"активных паттернов: {len([p for p in patterns if p['active']])} "
          f"(spec: tools/gate_antipatterns_patterns.json)")
    print(f"в скоупе: {len(in_scope)}")
    for rel, hits, kind in violations:
        print(f"  {kind} {rel}: {', '.join(hits)}")
    for rel, hits in allowlisted:
        print(f"  ALLOWLISTED {rel}: {', '.join(hits)}")
    rc = 1 if violations else 0
    print(f"G12: rc={rc}")
    return rc


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
