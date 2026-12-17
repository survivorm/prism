#!/usr/bin/env python3
"""Run-time pre-launch гейт для run_one.sh (17.12, Запрос 25): G9 + G15 семантика
на ФАЙЛЕ, который сейчас запускается (а не на репо-wide инкрементальном скоупе).

Норма (AGENTS-файлы фаз): «новые/изменённые скрипты обязаны использовать prism/»
(docs/RULES_CORE.md, п.3) и «trackio обязателен для ВСЕХ новых локальных (CPU)
экспериментов» (docs/RULES_EXPERIMENT.md §trackio). Коммит-гейты G9/G15 ловят
нарушение только при коммите; run_one — ловит ДО лонча (долго ждать до коммита —
дорого).

Правило (текстовая проверка, те же маски и тот же инкрементальный скоуп, что в
gate_core_import.py / gate_trackio.py — один источник семантики):
  * G9:  файл содержит `from prism` или `import prism`;
  * G15: файл содержит фактический trackio-вызов:
         init_trackio | finish_trackio | trackio.init | import trackio.
Скоуп — как у коммит-гейтов (иначе хук заблокировал бы перепуск 545 legacy-
скриптов «исторического долга», которые сами гейты не трогают):
  * tracked-файл «новый/изменённый» = дата ПОСЛЕДНЕГО коммита, его тронувшего,
    строго ПОЗЖЕ ADOPT_DATE гейта (G9: 2026-12-16, G15: 2026-12-17 — константы
    скопированы из гейтов);
  * untracked-файл = mtime (механика гейтов).
Файл вне скоупа обоих гейтов (legacy) проходит с пометкой, не с тишиной.
Файл, который ПИСЬМЕННО ОБЪЯСНЯЕТ, почему trackio нет, не проходит, если маска
совпала в комментарии — допуск осознанный: false-positive дешевле false-negative
на лонче.

Использование:
    tools/run_one_preflight.py <путь-к-скрипту.py> [<ещё.py> ...]
RC=0 — все файлы прошли; RC=1 — есть нарушение (run_one.sh отказывает в лонче).
Файлы, которых нет на диске относительно cwd, пропускаются с пометкой
(ошибка пути проявится при самом лонче — preflight не угадывает cwd).
"""
from __future__ import annotations

import datetime
import os
import re
import subprocess
import sys

# Одна маска на оба гейта — дословно те же паттерны, что в
# tools/gate_core_import.py (G9) и tools/gate_trackio.py (G15).
PRISM_IMPORT_RE = re.compile(r"from prism|import prism")
TRACKIO_RE = re.compile(r"init_trackio|finish_trackio|trackio\.init|import trackio")
# Даты внедрения — скопированы из гейтов (gate_core_import.py:53, gate_trackio.py:42).
G9_ADOPT = datetime.date(2026, 12, 16)
G15_ADOPT = datetime.date(2026, 12, 17)


def _git_last_touch_date(path: str, cwd: str) -> datetime.date | None:
    """Дата последнего коммита, тронувшего файл; None = не в коммитах (untracked)."""
    p = subprocess.run(
        ["git", "-C", cwd, "log", "-1", "--format=%cs", "--", path],
        capture_output=True, text=True)
    s = p.stdout.strip()
    if not s:
        return None
    return datetime.date.fromisoformat(s)


def scope_flags(path: str, cwd: str) -> tuple[bool, bool]:
    """(g9_in_scope, g15_in_scope) — ДОСЛОВНАЯ семантика коммит-гейтов
    («строго позже ADOPT_DATE», tracked = дата последнего тронувшего коммита,
    untracked = mtime). Хук не расширяет скоуп гейта: launch-гейт не обязан
    блокировать то, что коммит-гейт пропускает (прецедент: e16-батч,
    закоммиченный в сам день внедрения G9 — 2026-12-16 — вне скоупа гейта и
    вне скоупа хука)."""
    last = _git_last_touch_date(path, cwd)
    if last is None:
        # untracked = mtime (механика гейтов)
        d = datetime.date.fromtimestamp(os.path.getmtime(path))
        return d > G9_ADOPT, d > G15_ADOPT
    return last > G9_ADOPT, last > G15_ADOPT


def check_file(path: str, cwd: str = ".") -> tuple[list[str], str]:
    """Возвращает (нарушения, пометка скоупа)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    g9_scope, g15_scope = scope_flags(path, cwd)
    problems: list[str] = []
    if g9_scope and not PRISM_IMPORT_RE.search(text):
        problems.append("G9: нет 'from prism'/'import prism'")
    if g15_scope and not TRACKIO_RE.search(text):
        problems.append("G15: нет фактического trackio-вызова "
                        "(init_trackio|finish_trackio|trackio.init|import trackio)")
    note = "в скоупе" if (g9_scope or g15_scope) else "legacy (вне скоупа G9/G15 — пропуск)"
    return problems, note


def main(argv: list[str]) -> int:
    if not argv:
        print("использование: run_one_preflight.py <скрипт.py> [...]")
        return 2
    rc = 0
    for path in argv:
        if not os.path.isfile(path):
            print(f"PREFLIGHT SKIP {path}: файла нет относительно cwd — проверка при лонче")
            continue
        problems, note = check_file(path)
        if problems:
            rc = 1
            for p in problems:
                print(f"PREFLIGHT VIOLATION {path} ({note}): {p}")
        else:
            print(f"PREFLIGHT OK {path} ({note})")
    return rc


def selftest() -> int:
    import tempfile
    import shutil
    tmp = tempfile.mkdtemp(prefix="run_one_preflight_selftest_")
    try:
        # Файлы в tmp не в git-репо → скоуп по mtime. mtime ставим ЯВНО
        # (ADOPT + 30 дней / ADOPT - 30 дней), чтобы selftest не зависел от
        # даты прогона (в день внедрения «сейчас» == ADOPT_DATE).
        def _ts(d: datetime.date) -> float:
            return datetime.datetime(d.year, d.month, d.day).timestamp()
        new_ts = _ts(G15_ADOPT + datetime.timedelta(days=30))
        old_ts = _ts(G9_ADOPT - datetime.timedelta(days=30))
        good = os.path.join(tmp, "good.py")
        with open(good, "w", encoding="utf-8") as f:
            f.write("from prism.explog import ExpLog\nimport trackio\n")
        no_trackio = os.path.join(tmp, "no_trackio.py")
        with open(no_trackio, "w", encoding="utf-8") as f:
            f.write("from prism.explog import ExpLog\nprint('нет trackio')\n")
        no_prism = os.path.join(tmp, "no_prism.py")
        with open(no_prism, "w", encoding="utf-8") as f:
            f.write("import trackio\ntrackio.init(project='prism')\n")
        both_bad = os.path.join(tmp, "both_bad.py")
        with open(both_bad, "w", encoding="utf-8") as f:
            f.write("print('чистый скрипт без ядра и без trackio')\n")
        for pth in (good, no_trackio, no_prism, both_bad):
            os.utime(pth, (new_ts, new_ts))
        legacy = os.path.join(tmp, "legacy.py")
        with open(legacy, "w", encoding="utf-8") as f:
            f.write("print('legacy без prism и trackio')\n")
        os.utime(legacy, (old_ts, old_ts))

        p, note = check_file(good)
        assert p == [] and note == "в скоупе", f"хороший файл обязан проходить: {p} {note}"
        p, _ = check_file(no_trackio)
        assert len(p) == 1 and p[0].startswith("G15"), f"ожидался только G15, получено {p}"
        p, _ = check_file(no_prism)
        assert len(p) == 1 and p[0].startswith("G9"), f"ожидался только G9, получено {p}"
        p, _ = check_file(both_bad)
        assert len(p) == 2, f"ожидались оба нарушения, получено {p}"
        p, note = check_file(legacy)
        assert p == [] and "legacy" in note, f"legacy обязан проходить со скоуп-пометкой: {p} {note}"
        # RC-семантика через main()
        assert main([good]) == 0, "хороший файл => RC=0"
        assert main([no_trackio]) == 1, "без trackio => RC=1"
        assert main([no_prism]) == 1, "без prism-импорта => RC=1"
        assert main([both_bad]) == 1, "оба нарушения => RC=1"
        assert main([legacy]) == 0, "legacy (mtime до ADOPT) => RC=0"
        print("run_one_preflight selftest: маски + скоуп + RC-семантика работают")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    sys.exit(main(sys.argv[1:]))
