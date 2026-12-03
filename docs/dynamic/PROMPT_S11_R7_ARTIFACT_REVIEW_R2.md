Ты — внешний ревьюер кода в /home/survivor/work/prism. R2: ПОДТВЕРЖДЕНИЕ правок по
S11_R7_ARTIFACT_REVIEW_R1 (55be3ae9, REVISE: MAJOR 3 / MINOR 5 / NOTE 6). Все правки — слой
отчёта; артефакт/машина не трогались. Disk-only; модель НЕ грузить; в /data не ходить;
tool-вызовов ≤ 12.

## ОГРАНИЧЕНИЯ
- Сообщения ≤1500 симв.; файл писать ЧАСТЯМИ; маркер `S11_R7_ARTIFACT_REVIEW_R2_DONE` — ТОЛЬКО
  последней строкой последнего write. CJK-грег после каждого write.
- Исполнять можно: `--reanalyze`, disk-only python-сниппеты, чтения. Повторные прогоны — НЕТ.

## Sha-гейт (раздел 0, при несоответствии STOP)
- Артефакт `results/local_probe/s11_v3_probe_r7.json` — `1a71942244b9c243` (НЕ должен измениться).
- Отчёт `docs/dynamic/S11_R7_REPORT.md` — NEW (sha256sum, процитировать).
- Ответка `docs/dynamic/S11_R7_ARTIFACT_REVIEW_ANSWERS.md` — NEW.
- Код `58fad5061d2d1c8e`, ТЗ `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7`
  (НЕ должны измениться).

## Предмет (каждый пункт — фактом)
1. MAJOR-1: отчёт пишет «20, на 8 доках»; `selection.support.n_docs_qd=8` (а не 1).
2. MAJOR-2: отчёт цитирует медиана M = 5.3448, mean M = 5.7838; пересчитай из
   measure.positions (48 позиций) сам.
3. MAJOR-3: оговорка 3 отчёта — эффект = A^g(j_g) >= 2·A(j_g) (код :402); floor_r — порог
   R-шкалы, не delta_A; у всех 49 effect-проб delta_A <= 0.0104 (пересчитай из grafts.probes).
4. MINOR-1: атрибуция CAND_LT24 — Q_D: доковый гейт 21 >= 10 пройден, суб-статус по парам
   N_qd=20 < 24; Q_A: n_docs_qa_candidate=4 != 0 (не BAND_EMPTY), суб-статус по парам N_qa=4 < 24.
   Сверь с decide_g7s0 (:596-616).
5. MINOR-2: «584 = 296 фикс. + 48×6; G7_6 est==факт, budget 4000» — сверь с G7_6/meta.
6. MINOR-3: D-5/D-6/D-8 — по ТЗ:448-449 (нумерация); D-11 законно отсутствует (лог:2 ==
   producer_versions); D-7 — аналитический верх 528 = P_CAP, P_measured=48.
7. MINOR-4: `results/local_probe/s11_v3_probe_r7.json.reanalyze.json` (NEW) —
   gates_reanalyze.G7_7: ok=True, report_exists=True, hits=0; G7_8 ok=True diff 0.0.
   Перепуск: `--reanalyze results/local_probe/s11_v3_probe_r7.json --reanalyze-out /tmp/r2re.json`.
8. Честность оговорок: оговорка 1 (G7_8 на непустых контрастах не покрыт ничем — ни реальными,
   ни синтетическими; battery п.16 — только status-рассогласование) — сверь с battery
   (:1984-1992) и артефактом. Оговорка 4 (разрыв 289/47 → 20/4) — числа сверь с selection.
9. Посторонних правок в отчёте нет: каждый количественный факт NEW-отчёта — из артефакта
   (192/49/72, 0.6327/0.8367/0.875/0.9427, 21/8/20/4/4, 48, 5.3448/5.7838/5.5560, 613.8,
   288/0, 584/296, 12/12, 0.413).
10. Ответка: 8/8 принятых + NOTE 1-6 разобраны; долг r8 (MINOR-5, NOTE 1/2/5) зафиксирован.
11. Wordings: `wording7` на NEW-отчёт — hits 0 (self-check п.16 battery не менялся).
12. Артефакт/код/ТЗ/лог не изменились (sha-гейт + `git diff <82151fd-предыдущий>..82151fd --stat`).

## Вердикт
`VERDICT: PASS|REVISE` (PASS = все MAJOR/MINOR закрыты фактом, NEW-отчёт не завышает артефакт,
отчётный слой чист, артефакт/машина не тронуты).
Файл: `docs/dynamic/S11_R7_ARTIFACT_REVIEW_R2.md`.
Финальный ответ: путь, sha16, вердикт, счётчики, маркер.
