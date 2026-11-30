# PROMPT: внешнее ревью r33 (МИКРО-СКОУП) — ТЗ E-16s r21: перепин student + docstring-фикс

Ты — внешний ревьюер (read-only для репо; работаешь в /tmp/rev_r33). Единственное, что ты
пишешь в репо — файл ревью. НЕ грузи модели. Сомнение в provenance → STOP + запись.

## Контекст
Ревью r32 (PASS) закрыло r21. ПОСЛЕ него в r21-раунде сделана одна правка: в
`e16s_p0_student.py` docstring: токен из кириллического «лог» и латинских «its» → «логиты» (смешанная письменность; ТОЛЬКО комментарий,
без изменения поведения). Это изменило sha256 student-скрипта. За этим последовал re-pin:
таблица §3.4 ТЗ (`4f773621`→`aa08d498`), P0-pin в `e16s_machine_totality.py`
(`4f773621a268…`→`aa08d498f166…`), перепуск машины r21 (новый артефакт). Проверь, что
re-pin консистентен и ничего besides docstring в student не изменилось.

## Объекты (pinned — сверь sha256 ДО чтения)
- `docs/dynamic/TZ_E16s.md` — `eee054233a4bf05b8f3e3c3ed44da184f7099f23cf3e5211ebb9e1a8677300f8` (r21)
- `experiments/_audit_checks/e16s_machine_totality.py` — `6eaf932d924a8b273bc6a694a7c9dbcd75ef5d3c1980118b39c02dc5e594d79b`
- `results/E16s/machine_totality_r21.json` — `46eb87bc5d89de41793a1a995c5326a962997b62132616bf91185ffbab8d9a84`
- `experiments/_audit_checks/e16s_p0_student.py` — `aa08d498f166af1d8a83578bb0e863edf1098d6fb55453428b96a8b73bfe489b`
- предыдущее ревью: `docs/dynamic/E16S_TZ_REVIEW_r32.md` (PASS, описывает до-re-pin состояние)

## Что проверить
1. **Student-скрипт**: (a) смешанный токен (кириллица «лог» + латиница «its») отсутствует, «логиты» присутствует (docstring, строка ~6);
   (b) ДИФФ против pinned-версии r32 — ТОЛЬКО эта одна строка (используй `git show
   HEAD:experiments/_audit_checks/e16s_p0_student.py` как эталон до-ревью-цикла +
   описание r32; если HEAD не совпадает, сравни по логике: ищи другие расхождения —
   grep на `J_norm_probes`, `fused_j_norm_action`, ключевые функции; подтверди, что
   `J_norm_probes == 2`, пробы ones/√D и seed-0 randn, без [D,D]).
2. **Re-pin консистентен**: (a) таблица §3.4 ТЗ — student-строка `aa08d498`;
   (b) `e16s_machine_totality.py` P0-pin student = `aa08d498f166…` (полный sha);
   (c) в ТЗ/машине НЕТ старых `4f773621` (grep — 0 вхождений, кроме истории/ревью).
3. **Машина r21**: `E16S_MACHINE_OUT=/tmp/rev_r33/base.json .venv/bin/python
   experiments/_audit_checks/e16s_machine_totality.py` → `GATE: PASS []` и
   `cmp /tmp/rev_r33/base.json results/E16s/machine_totality_r21.json` побайто.
4. **Чейндлог r21** в шапке ТЗ упоминает re-pin (пункт про student-пробу) — правдив.
5. **Скан ТЗ на смешанные слова** (4 паттерна) — 0 (не должно регрессировать).

## Формат
`docs/dynamic/E16S_TZ_REVIEW_r33.md`: sha объектов, по пунктам 1–5 ВЫДЕРЖКА + OK/НАЙДЕНО,
в конце `VERDICT: PASS|REVISE|FAIL` + обоснование, финальная строка `E16S_TZ_REVIEW_r33_DONE`.
PASS = diff student только docstring, re-pin консистентен, машина побайто, скан 0.
