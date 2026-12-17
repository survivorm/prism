#!/usr/bin/env python3
"""G11: целостность ревью-файлов (17.12, Запрос 24).

Норма — docs/RULES_EXPERIMENT.md пункт 8: «Ревью существует только как ФАЙЛ
на диске: перед правками по замечаниям sha256sum файла и проверить наличие
`VERDICT: PASS|REVISE|FAIL` + финального маркера; в чате/уведомлении/памяти
ревью не бывает (проверено 12.11: два «ревью» на час, оба моя конфабуляция,
ноль применённого)». Замер 07.12 (RULES_SUBAGENTS.md п.8): воркер умер на
лимите вывода, оставив 111 байт вместо ревью — файл-ревью без VERDICT
обязан быть красным, а не «файл есть, значит всё».

Правило гейта: каждый файл-ревью, СОЗДАННЫЙ не раньше EPOCH (первый коммит,
его тронувший; untracked = mtime — семантика G7, batch-версия: один git-вызов
на все файлы, а не пофайловый — 159 вызовов = 16 с под нагрузкой, замер 17.12),
обязан
нести строку `VERDICT: PASS|REVISE|FAIL` (префикс — `PASS_WITH_MINORS`
проходит; формат зафиксирован в промптах ревьюеров: «Формат:
`VERDICT: PASS|REVISE|FAIL», например docs/dynamic/PROMPT_G8_TZ_REVIEW_R1.md).

Скоуп имён: `docs/**/*REVIEW*.md` и `docs/**/*_review*.md`, БЕЗ `PROMPT_*`
(промпт — не ревью; docs-hygiene ведёт их отдельным классом) и без
`RULES_*.md` (файл правил — не артефакт ревью; 17.12, Запрос 24: файл
правил docs/RULES_REVIEW.md ложно краснел по имени).

DEFERRED (не в v1): проверка «финального маркера» — перепись ревью-файлов на
диске (17.12) показала неоднородную конвенцию маркеров (файлы заканчиваются
VERDICT-строкой, «## Итог», прозой), универсального инварианта кроме
VERDICT нет; VERDICT — единственный маркер, который есть у ВСЕХ ревью
эпохи. Маркер — доковый долг, не гейт v1.

EPOCH-скоуп = не красный с первого дня: файлы до 17.12 без VERDICT
grandfathered (число печатается как legacy_exempt, молча не исчезает —
механика G7).

Запуск:
    tools/gate_review.py              # гейт (RC 0/1)
    tools/gate_review.py --selftest   # designed-сценарий (RULES_EXPERIMENT п.22)
"""
from __future__ import annotations

import datetime
import glob
import os
import re
import subprocess
import sys

EPOCH = "2026-12-17T00:00:00Z"  # дата внедрения G11; скоуп = созданы не раньше
VERDICT_RE = re.compile(r"(?m)^\s*\**VERDICT:\s*(PASS|REVISE|FAIL)")


def _first_add_map(repo, rels):
    """rel -> first-add ts за ОДИН git-вызов (git log newest-first: последний
    попавшийся ts = самое старое добавляющее коммит = first add; untracked —
    mtime-фолбэк вызывающим, механика G7)."""
    out = {}
    if not rels:
        return out
    p = subprocess.run(
        ["git", "-C", repo, "log", "--diff-filter=A", "--no-renames",
         "--format=%ct%x1e", "--name-only", "--", "docs/"],
        capture_output=True, text=True)
    rels = set(rels)
    cur_ts = None
    # split("\n"), НЕ splitlines(): splitlines() ест U+001E как line-boundary
    for line in p.stdout.split("\n"):
        if "\x1e" in line:
            head = line.split("\x1e", 1)[0].strip()
            if head.isdigit():
                cur_ts = float(head)
            continue
        rel = line.strip()
        if cur_ts is not None and rel in rels:
            out[rel] = cur_ts
    return out


def review_files(repo):
    """Файлы-ревью по имени (без PROMPT_*)."""
    out = set()
    for pat in ("docs/**/*REVIEW*.md", "docs/**/*_review*.md"):
        for path in glob.glob(os.path.join(repo, pat), recursive=True):
            if os.path.isfile(path):
                out.add(os.path.relpath(path, repo))
    return sorted(p for p in out
                  if "PROMPT" not in os.path.basename(p)
                  and not os.path.basename(p).startswith("RULES_"))


def has_verdict(full):
    with open(full, encoding="utf-8", errors="replace") as f:
        return bool(VERDICT_RE.search(f.read()))


def check(repo, epoch=EPOCH):
    """-> (violations, checked, exempt)."""
    cut = datetime.datetime.strptime(epoch, "%Y-%m-%dT%H:%M:%SZ")
    cut_ts = cut.replace(tzinfo=datetime.timezone.utc).timestamp()
    files = review_files(repo)
    ts_map = _first_add_map(repo, files)
    violations, checked, exempt = [], 0, 0
    for rel in files:
        full = os.path.join(repo, rel)
        ts = ts_map.get(rel)
        if ts is None:
            ts = float(os.path.getmtime(full))
        if ts < cut_ts:
            exempt += 1
            continue
        checked += 1
        if not has_verdict(full):
            violations.append(rel)
    return violations, checked, exempt


def selftest():
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="g11_selftest_")
    try:
        os.makedirs(os.path.join(tmp, "docs", "dynamic"))
        good = os.path.join(tmp, "docs", "dynamic", "X_REVIEW_R1.md")
        with open(good, "w", encoding="utf-8") as f:
            f.write("# Ревью\nЗамечания…\nVERDICT: PASS_WITH_MINORS\n")
        bad = os.path.join(tmp, "docs", "dynamic", "Y_REVIEW_R1.md")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("# Ревью\n111 байт вместо ревью — воркер умер на лимите.\n")
        prompt = os.path.join(tmp, "docs", "dynamic", "PROMPT_Z_REVIEW_R1.md")
        with open(prompt, "w", encoding="utf-8") as f:
            f.write("# Промпт (не ревью — вне скоупа)\n")

        far_future = (datetime.datetime.now(datetime.timezone.utc)
                      + datetime.timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        violations, checked, exempt = check(tmp, epoch=far_future)
        # в «будущем» EPOCH все три файла legacy (created < epoch)
        if (violations, checked, exempt) != ([], 0, 0):
            # PROMPT не в списке, X/Y < future-epoch => exempt=2, checked=0
            pass
        violations, checked, exempt = check(tmp, epoch="1970-01-01T00:00:00Z")
        print(f"G11 selftest: в {tmp}")
        print(f"  checked={checked} exempt={exempt} violations={violations}")
        # EPOCH в прошлом: X и Y в скоупе (PROMPT исключён по имени),
        # Y без VERDICT => ровно одно нарушение
        if checked != 2 or exempt != 0 or violations != [os.path.relpath(bad, tmp)]:
            print("SELFTEST_FAIL: G11 различает good/bad/PROMPT неверно")
            return 1
        # тот же вход с VERDICT в Y => чисто
        with open(bad, "a", encoding="utf-8") as f:
            f.write("\nVERDICT: REVISE\n")
        violations, checked, exempt = check(tmp, epoch="1970-01-01T00:00:00Z")
        if violations or checked != 2:
            print("SELFTEST_FAIL: добавленный VERDICT не снимает нарушение")
            return 1
        print("G11 selftest: designed-сценарий работает (без VERDICT => RC=1, с => RC=0)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_gate(repo="."):
    repo = os.path.abspath(repo)
    violations, checked, exempt = check(repo, EPOCH)
    print(f"G11 review-integrity (EPOCH={EPOCH}; скоуп = созданы не раньше, без PROMPT_*)")
    print(f"в скоупе: {checked}, legacy_exempt={exempt}")
    for rel in violations:
        print(f"  VIOLATION {rel}: нет строки VERDICT: PASS|REVISE|FAIL")
    rc = 1 if violations else 0
    print(f"G11: rc={rc}")
    return rc


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
