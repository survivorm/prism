#!/usr/bin/env python3
"""G9: гейт «новый экспериментальный скрипт обязан импортировать ядро prism/».

Норма — AGENTS.md «Ядро prism/: сначала карта, потом код», п.3 (16.12, по указанию
оператора). Прозовые требования не работали (122 файла из 678 импортируют prism —
результат многолетних «надо переиспользовать»), поэтому теперь гейт.

Правило: каждый *.py в experiments/ и tools/ обязан содержать `from prism` или
`import prism` (текстовая проверка; канон «импортирует ядро» = `from prism`,
docs/TZ_PRISMCORE_STATS_KERNEL.md §0.1 — `import prism` без обращения к символу
ничего о принятии не говорит, но для ПРАВИЛА «что-то импортировать» оба вида
считаем исполняющим).

Скоуп инкрементальный: проверяются ТОЛЬКО файлы, изменённые строго ПОСЛЕ даты
внедрения ADOPT_DATE; остальные — сводка «исторический долг». Так гейт зелёный
сегодня и краснеет на новом файле, а не на 556 существующих.
  * tracked-файл «изменён» = дата последнего коммита, его тронувшего (одно
    `git log --since --name-only` на весь скоуп — воспроизводимо при клоне);
  * untracked-файл «изменён» = mtime (он ещё не в коммитах).

Известные нарушения в скоупе — tools/gate_allowlist.txt, записи `G9<TAB>путь
<TAB>links=0<TAB>причина`; links=0 = число prism-импортов файла на момент записи.
Если файл потом начинает импортировать prism — ALLOWLIST_UNUSED, RC=1 (allowlist
обязан уменьшаться, как и у G2).

Исключение-зачем: сам этот гейт НЕ импортирует prism — импорт любого модуля
прим/ запускает prism/__init__.py (torch-цепочка), замер 13.5 s на 16.12 — это
съело бы >20% бюджета гейта в 60 s (gate_all уже упирался в него под нагрузкой).
Гейт — сканнер текста, общей статистической логики в нём нет (AGENTS п.1 не
нарушает). Пока файл не тронут после ADOPT_DATE, он вне скоупа.

Запуск:
    tools/gate_core_import.py            # гейт (RC 0/1)
    tools/gate_core_import.py --selftest # САМО-ТЕСТ отдельно (AGENTS п.11д):
    # мутационная пара синтетических файлов во временном каталоге — с
    # `from prism.explog import ExpLog` проходит, без импортов валится, файл
    # в allowlist не валит. Если гейт-логика сломана, само-тест падает ДО
    # любой основной проверки.
"""
from __future__ import annotations

import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_allowlist  # общий разбор allowlist (G1/G2/G6) — четвёртую копию не пишем

ADOPT_DATE = datetime.date(2026, 12, 16)  # дата внедрения G9; скоуп = строго позже
SCOPE_DIRS = ("experiments", "tools")
SKIP_DIRS = ("__pycache__", ".venv")
IMPORT_RE = re.compile(r"from prism|import prism")


def has_core_import(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return bool(IMPORT_RE.search(f.read()))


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
            for dirpath, dirnames, filenames in os.walk(full):
                dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
                for fn in filenames:
                    if fn.endswith(".py"):
                        out.add(os.path.relpath(os.path.join(dirpath, fn), repo))
        elif path.endswith(".py"):
            out.add(path)
    return out


def changed_after_adopt(repo):
    """Трacked-файлы, тронутые коммитами строго после ADOPT_DATE (один git-вызов)."""
    nxt = ADOPT_DATE + datetime.timedelta(days=1)
    p = subprocess.run(
        ["git", "log", f"--since={nxt.isoformat()}", "--name-only",
         "--pretty=format:", "--", "experiments", "tools"],
        cwd=repo, capture_output=True, text=True)
    return {l.strip() for l in p.stdout.splitlines() if l.strip().endswith(".py")}


def adoption_count(repo):
    """Тренд-метрика: канон §0.1 — `grep -rl "from prism" experiments/ tools/ | wc -l`."""
    p = subprocess.run(["grep", "-rl", "from prism", "experiments/", "tools/"],
                       cwd=repo, capture_output=True, text=True)
    return len([l for l in p.stdout.splitlines() if l.strip()])


def selftest():
    tmp = tempfile.mkdtemp(prefix="g9_selftest_")
    try:
        files = {
            "good.py": "from prism.explog import ExpLog\nlog = ExpLog()\nlog('ok')\n",
            "bad.py": "import os\nprint(os.getpid())\n",
            "allowed_bad.py": "import os\nprint(os.getpid())\n",
        }
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(text)
        al_path = os.path.join(tmp, "gate_allowlist.txt")
        with open(al_path, "w", encoding="utf-8") as f:
            f.write("G9\tallowed_bad.py\tlinks=0\tselftest: известное нарушение\n")
        allow = {e["path"] for e in gate_allowlist.load_entries(al_path)
                 if e["gate"] == "G9"}

        def status(name):
            if has_core_import(os.path.join(tmp, name)):
                return "pass"
            if name in allow:
                return "allowlisted (не валит)"
            return "FAIL (нарушение, RC=1)"

        results = {n: status(n) for n in files}
        expected = {"good.py": "pass", "bad.py": "FAIL (нарушение, RC=1)",
                    "allowed_bad.py": "allowlisted (не валит)"}
        print(f"G9 selftest: синтетические файлы в {tmp}")
        for n in ("good.py", "bad.py", "allowed_bad.py"):
            print(f"  {n}: {results[n]} (ожидалось: {expected[n]})")
        if any(results[n] != expected[n] for n in expected):
            print("SELFTEST_FAIL: гейт-логика различает pass/fail/allowlist неверно — "
                  "основная проверка не запускается")
            return 1
        print("G9 selftest: мутационная пара работает (файл без импортов валится, "
              "allowlist-файл не валит)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_gate(repo):
    repo = os.path.abspath(repo)
    allow = gate_allowlist.load_for("G9", gate_allowlist.default_path(repo),
                                    require_links=True)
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
            if not has_core_import(full):
                debt.append(rel)
            continue
        in_scope.append(rel)
        if rel in allow:
            if has_core_import(full):
                print(f"ALLOWLIST_UNUSED G9 {rel}: prism-импорт появился — запись "
                      f"устарела, allowlist обязан уменьшаться")
                return 1
            allowlisted.append(rel)
            continue
        if not has_core_import(full):
            violations.append(rel)

    adopt = adoption_count(repo)
    total_py = len([f for f in repo_py_files(repo)])
    print(f"G9 core-import (ADOPT_DATE={ADOPT_DATE.isoformat()}; скоуп = изменено строго позже)")
    print(f"py-файлов в experiments/+tools/: {total_py}")
    print(f"в скоупе: {len(in_scope)}")
    print(f"нарушений: {len(violations)}")
    for v in violations:
        print(f"  VIOLATION {v}")
    print(f"в allowlist (в скоупе, RC не влияют): {len(allowlisted)}")
    for v in allowlisted:
        print(f"  ALLOWLISTED {v}")
    print(f"исторический долг (вне скоупа, без prism-импорта): {len(debt)}")
    print(f"adoption-тренд (`grep -rl \"from prism\" experiments/ tools/`): {adopt} файлов "
          f"(пин 122 на 2026-12-16, TZ_PRISMCORE_STATS_KERNEL §0.1)")
    rc = 1 if violations else 0
    print(f"G9: rc={rc}")
    return rc


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
