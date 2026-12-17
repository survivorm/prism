#!/usr/bin/env python3
"""G10: mixed-script скан staged-доков и staged-кода (17.12, Запрос 24).

Норма — RULES_SUBAGENTS.md п.7 (CJK-гейт) + docs/RULES_GIT.md «Терминология»
(mixed-script скан после правок русских доков). Правила дословно: «Файлы,
написанные воркером, гонять через CJK-гейт до коммита:
grep -nP с диапазонами CJK (3000-9fff, 3040-30ff) и хангыль (ac00-d7af)
<файлы>» — «чек только по файлам текущей правки (репо-wide grep никогда
не будет чист). Диапазон обязан включать хангыль». Дополнение оператора
(17.12, Запрос 24): латинская буква НАПРЯМУЮ соседствует с кириллической —
99.9% ошибка (иначе переформулировать, напр. «exp'ы» — разделитель спасает).

Две маски:
  M1 (CJK/Hangul):  unicode-диапазоны U+3000–U+9FFF, U+3040–U+30FF, U+AC00–U+D7AF
  M2 (adjacency):   [а-яёА-ЯЁ][A-Za-z]  или  [A-Za-z][а-яёА-ЯЁ]

Скоуп = STAGED-файлы (.md и .py) — «файлы текущей правки» (git diff --cached).
Gate_all без staged-файлов = «нечего сканировать», RC=0 — гейт кусает на
коммите, а не на каждом ручном прогоне. `--all` — ручной repo-wide прогон
(диагностика, не для gate_all).

Известные ложные срабатывания в скоупе — tools/gate_allowlist.txt, запись
`G10<TAB>путь<TAB>links=K<TAB>причина`; links = ЧИСЛО ХИТОВ на момент записи.
actual != links — ALLOWLIST_STALE/UNUSED, RC=1 (allowlist обязан уменьшаться).

Запуск:
    tools/gate_mixedscript.py            # гейт (RC 0/1)
    tools/gate_mixedscript.py --all      # repo-wide диагностика (.md/.py)
    tools/gate_mixedscript.py --selftest # мутационная пара (RULES_EXPERIMENT п.11д)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_allowlist

MASK_CJK = re.compile(r"[\u3000-\u9fff\u3040-\u30ff\uac00-\ud7af]")
# Направление «латинская → кириллическая» не считает хитом латинскую букву
# после бэкслеша: в Python-источнике `\nЗ`/`\tп` — экскейп последовательности
# в строковом литерале, а не mixed-script (проверено 17.12 на fixtures
# tools/test_gates.py: `\tизвестный` ложно краснел).
MASK_ADJ = re.compile(r"[а-яёА-ЯЁ][A-Za-z]|(?<!\\)[A-Za-z][а-яёА-ЯЁ]")
EXTS = (".md", ".py")


def staged_files(repo):
    """Staged-файлы (git diff --cached), .md/.py, существующие на диске."""
    p = subprocess.run(["git", "diff", "--cached", "--name-only"],
                       cwd=repo, capture_output=True, text=True)
    out = []
    for line in p.stdout.splitlines():
        rel = line.strip().strip('"')
        if not rel or not rel.endswith(EXTS):
            continue
        full = os.path.join(repo, rel)
        if os.path.isfile(full):
            out.append(rel)
    return sorted(out)


def repo_files(repo):
    out = []
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".venv", ".git")]
        for fn in filenames:
            if fn.endswith(EXTS):
                out.append(os.path.relpath(os.path.join(dirpath, fn), repo))
    return sorted(out)


def scan_text(text):
    """-> [(line_no, mask_id, snippet)] — все хиты обеих масок."""
    hits = []
    for i, line in enumerate(text.split("\n"), 1):
        if MASK_CJK.search(line):
            hits.append((i, "M1_CJK", line.strip()[:100]))
        m = MASK_ADJ.search(line)
        if m:
            s = max(0, m.start() - 12)
            e = min(len(line), m.end() + 12)
            hits.append((i, "M2_ADJ", line[s:e].strip()))
    return hits


def scan_file(full):
    with open(full, encoding="utf-8", errors="replace") as f:
        return scan_text(f.read())


def selftest():
    import shutil
    tmp = tempfile.mkdtemp(prefix="g10_selftest_")
    try:
        cases = {
            "bad_adj.md": "это sensitivity и Massа\n",
            "bad_cjk.md": "масса практически均匀 распределена\n",
            "good_sep.md": "эксп'ы и pre-рег и TZ §14.5\n",
            "good_pure.md": "чистая кириллица и чистый english\n",
            "good_escape.md": "строка в Python-источнике: Ревью\\nЗамечания\\tДизайн\n",
            "allowed_bad.md": "это defectв кириллическом контексте\n",
        }
        for name, text in cases.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(text)
        results = {}
        for name in ("bad_adj.md", "bad_cjk.md", "good_sep.md", "good_pure.md",
                     "good_escape.md", "allowed_bad.md"):
            results[name] = len(scan_file(os.path.join(tmp, name)))
        expected_hits = {"bad_adj.md": 1, "bad_cjk.md": 1, "good_sep.md": 0,
                         "good_pure.md": 0, "good_escape.md": 0,
                         "allowed_bad.md": 1}
        print(f"G10 selftest: синтетические файлы в {tmp}")
        for n in ("bad_adj.md", "bad_cjk.md", "good_sep.md", "good_pure.md",
                  "good_escape.md", "allowed_bad.md"):
            print(f"  {n}: хитов={results[n]} (ожидалось: {expected_hits[n]})")
        if results != expected_hits:
            print("SELFTEST_FAIL: маски различают bad/good неверно")
            return 1
        al_path = os.path.join(tmp, "gate_allowlist.txt")
        with open(al_path, "w", encoding="utf-8") as f:
            f.write("G10\tallowed_bad.md\tlinks=1\tselftest: известный хит\n")
        allow = gate_allowlist.load_for("G10", al_path, require_links=True)
        actual = len(scan_file(os.path.join(tmp, "allowed_bad.md")))
        if "allowed_bad.md" not in allow or actual != allow["allowed_bad.md"]["links"]:
            print("SELFTEST_FAIL: allowlist-семантика (links = число хитов) сломана")
            return 1
        print("G10 selftest: маски + allowlist-семантика работают")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_gate(repo, allow_path=None):
    repo = os.path.abspath(repo)
    allow_path = allow_path or gate_allowlist.default_path(repo)
    allow = gate_allowlist.load_for("G10", allow_path, require_links=True)
    files = staged_files(repo)
    print(f"G10 mixed-script (скоуп = staged .md/.py; маски M1 CJK/Hangul, M2 adjacency)")
    print(f"staged файлов в скоупе: {len(files)}")
    if not files:
        print("staged-файлов нет — нечего сканировать (гейт кусает на коммите)")
        print("G10: rc=0")
        return 0
    rc = 0
    total_viol = 0
    for rel in files:
        full = os.path.join(repo, rel)
        hits = scan_file(full)
        n = len(hits)
        if rel in allow:
            if n == 0:
                print(f"ALLOWLIST_UNUSED G10 {rel}: хитов 0, запись links="
                      f"{allow[rel]['links']} устарела — allowlist обязан уменьшаться")
                rc = 1
            elif n != allow[rel]["links"]:
                print(f"ALLOWLIST_STALE G10 {rel}: хитов {n} != links="
                      f"{allow[rel]['links']} — запись устарела")
                rc = 1
            else:
                print(f"  ALLOWLISTED {rel}: хитов {n} (записано links={n})")
            continue
        if n:
            rc = 1
            total_viol += n
            print(f"  VIOLATION {rel}: хитов {n}")
            for line_no, mask, snippet in hits[:5]:
                print(f"    {mask} L{line_no}: {snippet}")
            if n > 5:
                print(f"    … ещё {n - 5}")
    print(f"G10: нарушений {total_viol}")
    print(f"G10: rc={rc}")
    return rc


def run_all(repo):
    print("G10 --all (repo-wide диагностика, не для gate_all)")
    total = 0
    for rel in repo_files(repo):
        hits = scan_file(os.path.join(repo, rel))
        if hits:
            total += len(hits)
            print(f"  {rel}: хитов {len(hits)} (первые 3:)")
            for line_no, mask, snippet in hits[:3]:
                print(f"    {mask} L{line_no}: {snippet}")
    print(f"G10 --all: всего хитов {total} (история чистой не будет — диагностика)")
    return 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    if "--all" in argv:
        return run_all(".")
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
