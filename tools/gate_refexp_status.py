#!/usr/bin/env python3
"""G14: **Status:** в карточках экспериментов docs/ref-exp.md (17.12, Запрос 26).

Норма — docs/METHODOLOGY_QUESTION_CLOSURE.md §6: «карточка эксперимента в
docs/ref-exp.md содержит блок **Status:**». Правило моложе доков: 60+
legacy-карточек E-линии Status не имеют — полный скан был бы красным с
первого дня = декорация (п.22 RULES_EXPERIMENT), поэтому гейт
ИНКРЕМЕНТАЛЬНЫЙ (та же логика, что у G9/G12 с ADOPT_DATE, но на уровне
секций, а не файлов):

  C1 (регрессия): секция, имевшая **Status:** в git HEAD, обязана держать
     её и в рабочем дереве — карточка не теряет Status.
  C2 (новые карточки): НОВАЯ секция (её заголовка нет в HEAD), чей
     заголовок начинается с идентификатора эксперимента
     (E-…/E…/AT…/SB…/S<nn>/B.<n>), обязана содержать **Status:**.
     Секции без идентификатора («1. Протокол», «Блок „…“», «6. Открытые
     пункты») — не карточки, не проверяются.
  C3 (долг): статус, чей ПЕРВЫЙ токен значения — долг (NOT_RESOLVED, OPEN,
     NOT_TESTABLE, below_resolution, INCONCLUSIVE, INSERTION_ONLY —
     Q-CLOSURE §1: «не состояния, это долг»), обязан нести `next_step` и
     `budget` на той же строке (Q-CLOSURE §4).

Scope = docs/ref-exp.md только (line в paper.md §4 — deferred, §6 правила).
Без allowlist: legacy-карточки не флагуются вовсе (исключение по дизайну,
не запись в файле исключений).

Запуск:
    tools/gate_refexp_status.py            # гейт (RC 0/1)
    tools/gate_refexp_status.py --selftest # мутационная пара (п.11д)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

REFEXP = "docs/ref-exp.md"
HEADING_RE = re.compile(r"^(#{2,5})\s+(.*\S)\s*$")
STATUS_RE = re.compile(r"\*\*Status:\*\*\s*(.*)")
# Идентификаторы экспериментов в заголовке карточки (house-номенклатура
# ref-exp.md: E-0.1, E-27.5/27.6, E-28 Semantika, E16s SB5, AT0_1, AT8_7,
# AT2e, SB1, SB2b r3, S11, B.3). «1. Протокол»/«Блок …»/«Вопрос T8 …»
# не совпадают — это протоколы/группировки/карточка закрытия, не карточки.
CARD_RE = re.compile(r"^(?:E-?\d|AT\d|SB\d|S\d{1,2}\b|B\.\d)")
# Долговые метки Q-CLOSURE §1 («не состояния — долг, обязан нести next_step
# с бюджетом»). OPEN — долг в форме §6 («OPEN (долг: <next_step>)»).
DEBT_TOKENS = {"NOT_RESOLVED", "OPEN", "NOT_TESTABLE", "below_resolution",
               "INCONCLUSIVE", "INSERTION_ONLY"}


def parse_sections(text):
    """Секции (уровень, заголовок, тело до следующего заголовка любого уровня)."""
    secs = []
    cur = None
    for i, l in enumerate(text.split("\n"), 1):
        m = HEADING_RE.match(l)
        if m:
            if cur is not None:
                secs.append(cur)
            cur = {"line": i, "level": len(m.group(1)),
                   "title": re.sub(r"\s+", " ", m.group(2)).strip(),
                   "body": []}
        elif cur is not None:
            cur["body"].append(l)
    if cur is not None:
        secs.append(cur)
    for s in secs:
        s["has_status"] = any(STATUS_RE.search(l) for l in s["body"])
    return secs


def _status_value(line):
    m = STATUS_RE.search(line)
    if not m:
        return None
    val = m.group(1).strip()
    if val.startswith("`"):
        tok = val[1:].split("`", 1)[0].strip()
    else:
        tok = re.split(r"[\s:(]", val, maxsplit=1)[0].strip()
    return tok


def check_c3(text):
    """Долговые статусы без next_step/budget (Q-CLOSURE §4)."""
    out = []
    for i, l in enumerate(text.split("\n"), 1):
        if "**Status:**" not in l:
            continue
        tok = _status_value(l)
        if tok in DEBT_TOKENS and ("next_step" not in l or "budget" not in l):
            out.append(f"C3 DEBT_MISSING L{i}: статус {tok!r} без next_step/budget "
                       f"(Q-CLOSURE §4): {l[:80]}…")
    return out


def check_c1_c2(head_text, work_text):
    """C1: потерянный Status; C2: новая карточка без Status."""
    head = {(s["level"], s["title"]): s["has_status"] for s in parse_sections(head_text)}
    lost, newcard = [], []
    for s in parse_sections(work_text):
        key = (s["level"], s["title"])
        if key in head:
            if head[key] and not s["has_status"]:
                lost.append(f"C1 STATUS_LOST L{s['line']}: секция «{s['title'][:60]}» "
                            f"имела **Status:** в HEAD, в рабочем дереве его нет")
        else:
            if CARD_RE.match(s["title"]) and not s["has_status"]:
                newcard.append(f"C2 NEW_CARD_NO_STATUS L{s['line']}: новая карточка "
                               f"«{s['title'][:60]}» без **Status:** (Q-CLOSURE §6)")
    return lost + newcard


def selftest():
    base_head = (
        "## AT99 — Тестовая линия (CPU)\n"
        "\n"
        "**Status:** `ANSWER_YES` (selftest) — всё хорошо.\n"
        "\n"
        "## 1. Протокол\n"
        "\n"
        "Текст протокола.\n"
    )
    results = {}

    # C1: карточка потеряла Status → красное
    w1 = base_head.replace("**Status:** `ANSWER_YES` (selftest) — всё хорошо.\n",
                           "Теперь здесь нет статуса.\n")
    results["c1_lost"] = check_c1_c2(base_head, w1)

    # C2: новая карточка без Status → красное
    w2 = base_head + "\n## AT98 — Новая карточка (CPU)\n\nТело без статуса.\n"
    results["c2_new_card"] = check_c1_c2(base_head, w2)

    # Новая НЕ-карточка (протокол) без Status → зелёное
    w3 = base_head + "\n## 7. Новый раздел\n\nТело без статуса.\n"
    results["c2_noncard_ok"] = check_c1_c2(base_head, w3)

    # Новая карточка С Status → зелёное
    w4 = base_head + "\n## SB99 — Ещё одна (r1)\n\n**Status:** `ANSWER_NO` (selftest).\n"
    results["c2_new_card_ok"] = check_c1_c2(base_head, w4)

    # C3: долг без next_step/budget → красное
    w5 = "## AT99 — Тестовая линия (CPU)\n\n**Status:** `NOT_RESOLVED` — ждём прогонов.\n"
    results["c3_debt_missing"] = check_c3(w5)

    # C3: долг С next_step/budget → зелёное
    w6 = ("## AT99 — Тестовая линия (CPU)\n\n**Status:** `NOT_RESOLVED` (машина r2) — "
          "next_step: P1-перепуск; budget: один CPU-прогон (~30 мин).\n")
    results["c3_debt_ok"] = check_c3(w6)

    # C3: ANSWER_YES со словом NOT_RESOLVED в скоупе (не первый токен) → зелёное
    w7 = ("## AT99 — Тестовая линия (CPU)\n\n**Status:** `ANSWER_YES` (r1) — "
          "R4 = `NOT_RESOLVED` (UNKNOWN_POWER) — next_step: доки; budget: пре-рег.\n")
    results["c3_yes_with_mention_ok"] = check_c3(w7)

    exp = {
        "c1_lost": 1, "c2_new_card": 1, "c2_noncard_ok": 0,
        "c2_new_card_ok": 0, "c3_debt_missing": 1, "c3_debt_ok": 0,
        "c3_yes_with_mention_ok": 0,
    }
    ok = True
    for name, viol in results.items():
        got = 1 if viol else 0
        want = exp[name]
        mark = "OK " if got == want else "FAIL"
        if got != want:
            ok = False
        print(f"  [{mark}] {name}: нарушений={len(viol)} (ожидалось {'>0' if want else '0'})")
        for v in viol:
            print(f"         {v}")
    if not ok:
        print("G14 SELFTEST_FAIL")
        return 1
    print("G14 selftest: C1/C2/C3 падают на своих дефектах, зелёные случаи зелёные")
    return 0


def run_gate(repo="."):
    repo = os.path.abspath(repo)
    path = os.path.join(repo, REFEXP)
    if not os.path.exists(path):
        print(f"G14: {REFEXP} отсутствует — ничего проверять (rc=0)")
        print("G14: rc=0")
        return 0
    text = open(path, encoding="utf-8").read()
    p = subprocess.run(["git", "show", f"HEAD:{REFEXP}"], cwd=repo,
                       capture_output=True, text=True)
    head_text = p.stdout if p.returncode == 0 else None

    violations = check_c3(text)
    head_status_lines = 0
    if head_text is not None:
        violations += check_c1_c2(head_text, text)
        head_status_lines = sum(1 for l in head_text.split("\n") if "**Status:**" in l)
    else:
        print(f"G14: HEAD:{REFEXP} не прочитан (нет git/HEAD?) — C1/C2 пропущены")

    work_status_lines = sum(1 for l in text.split("\n") if "**Status:**" in l)
    print(f"G14 refexp-status (Q-CLOSURE §6; scope = {REFEXP}; "
          f"C1 регрессия против HEAD + C2 новые карточки + C3 долг без next_step/budget; "
          f"legacy-карточки без Status не флагуются — гейт инкрементальный)")
    print(f"строки **Status:**: HEAD={head_status_lines}, рабочее дерево={work_status_lines}")
    print(f"нарушений: {len(violations)}")
    for v in violations:
        print(f"  VIOLATION {v}")
    rc = 1 if violations else 0
    print(f"G14: rc={rc}")
    return rc


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_gate(".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
