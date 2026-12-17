#!/usr/bin/env python3
"""G15: trackio обязан быть в НОВОМ эксперимент-скрипте (17.12, Запрос 24).

Норма — docs/RULES_EXPERIMENT.md §trackio: «Обязательно для ВСЕХ новых
локальных (CPU) экспериментов. Прогон без trackio = прогон без засчитанных
тайм-меток (правило 7.2)». Прописанное правило не работало (механика G9,
дословно: «Прозовые требования не работали… поэтому теперь гейт»).

Правило: каждый .py в experiments/, изменённый строго ПОСЛЕ ADOPT_DATE,
обязан ИСПОЛЬЗОВАТЬ trackio — фактический вызов, а не упоминание в докстринге
(текстовая проверка по канону): `init_trackio` | `finish_trackio` |
`trackio.init` | `import trackio`. Файл, который ПИСЬМЕННО ОБЪЯСНЯЕТ, почему
trackio нет (Kaggle-прогон), не проходит — и не должен: такие файлы идут в
allowlist с причиной (правило само говорит: «Kaggle (T4/TPU) прогоны
trackio на kernel НЕ пишут»).

Скоуп инкрементальный (механика G9, дословно): tracked = дата последнего
коммита, его тронувшего; untracked = mtime. Только experiments/ (tools/ —
не эксперименты; trackio_migration.py и гейты — не прогоны).

Известные исключения — tools/gate_allowlist.txt, запись
`G15<TAB>путь<TAB>links=0<TAB>причина`; links=0 — число trackio-вызовов на
момент записи. Если файл потом начинает использовать trackio —
ALLOWLIST_UNUSED, RC=1 (allowlist обязан уменьшаться).

Запуск:
    tools/gate_trackio.py            # гейт (RC 0/1)
    tools/gate_trackio.py --selftest # мутационная пара (RULES_EXPERIMENT п.11д)
"""
from __future__ import annotations

import datetime
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_allowlist  # общий разбор allowlist (G1/G2/G6/G9) — копию не пишем

ADOPT_DATE = datetime.date(2026, 12, 17)  # дата внедрения G15; скоуп = строго позже
SCOPE_DIRS = ("experiments",)
SKIP_DIRS = ("__pycache__", ".venv")
TRACKIO_RE = re.compile(r"init_trackio|finish_trackio|trackio\.init|import trackio")


def has_trackio_use(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return bool(TRACKIO_RE.search(f.read()))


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
         "--pretty=format:", "--", "experiments"],
        cwd=repo, capture_output=True, text=True)
    return {l.strip() for l in p.stdout.splitlines() if l.strip().endswith(".py")}


def selftest():
    import shutil
    tmp = tempfile.mkdtemp(prefix="g15_selftest_")
    try:
        files = {
            "good.py": "tr = M.init_trackio(cfg)\nM.finish_trackio(tr)\n",
            "good_plain.py": "import trackio\ntrackio.init(project='prism')\n",
            "bad_mention.py": "# этот скрипт не пишет trackio (Kaggle-прогон)\nprint('hello')\n",
            "allowed_bad.py": "print('kaggle-only, trackio на kernel не пишут')\n",
        }
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(text)
        results = {n: has_trackio_use(os.path.join(tmp, n)) for n in files}
        expected = {"good.py": True, "good_plain.py": True,
                    "bad_mention.py": False, "allowed_bad.py": False}
        print(f"G15 selftest: синтетические файлы в {tmp}")
        for n in files:
            print(f"  {n}: trackio={'есть' if results[n] else 'нет'} "
                  f"(ожидалось: {'есть' if expected[n] else 'нет'})")
        if results != expected:
            print("SELFTEST_FAIL: упоминание в комментарии прошло как использование — "
                  "маска ловит прозу, а не вызов")
            return 1
        al_path = os.path.join(tmp, "gate_allowlist.txt")
        with open(al_path, "w", encoding="utf-8") as f:
            f.write("G15\tallowed_bad.py\tlinks=0\tselftest: Kaggle-прогон\n")
        allow = gate_allowlist.load_for("G15", al_path, require_links=False)
        if "allowed_bad.py" not in allow:
            print("SELFTEST_FAIL: allowlist не прочитан")
            return 1
        print("G15 selftest: маска различает вызов/упоминание, allowlist работает")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_gate(repo="."):
    repo = os.path.abspath(repo)
    allow = gate_allowlist.load_for("G15", gate_allowlist.default_path(repo),
                                    require_links=False)
    untracked = untracked_py(repo)
    touched = changed_after_adopt(repo)

    in_scope, violations, allowlisted = [], [], []
    for rel in repo_py_files(repo):
        full = os.path.join(repo, rel)
        if rel in untracked:
            in_scope_flag = datetime.date.fromtimestamp(os.path.getmtime(full)) > ADOPT_DATE
        else:
            in_scope_flag = rel in touched
        if not in_scope_flag:
            continue
        in_scope.append(rel)
        if rel in allow:
            if has_trackio_use(full):
                print(f"ALLOWLIST_UNUSED G15 {rel}: trackio-использование появилось — "
                      f"запись устарела, allowlist обязан уменьшаться")
                return 1
            allowlisted.append(rel)
            continue
        if not has_trackio_use(full):
            violations.append(rel)

    print(f"G15 trackio (ADOPT_DATE={ADOPT_DATE.isoformat()}; скоуп = experiments/, "
          f"изменено строго позже; требование = фактический вызов)")
    print(f"в скоупе: {len(in_scope)}")
    print(f"нарушений: {len(violations)}")
    for v in violations:
        print(f"  VIOLATION {v}: нет trackio-вызова (init_trackio|finish_trackio|"
              f"trackio.init|import trackio)")
    print(f"в allowlist (Kaggle/прочее, RC не влияют): {len(allowlisted)}")
    for v in allowlisted:
        print(f"  ALLOWLISTED {v}")
    rc = 1 if violations else 0
    print(f"G15: rc={rc}")
    return rc


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
