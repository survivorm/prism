Ты — внешний ревьюер в /home/survivor/work/prism. Предмет: АРТЕФАКТ и ОТЧЁТ полного прогона S11 r7
(графтовый зонд, 48 доков). Disk-only; модель НЕ грузить; в /data не ходить; tool-вызовов ≤ 14.

## ОГРАНИЧЕНИЯ
- Сообщения ≤1500 симв.; файл писать ЧАСТЯМИ (скелет после sha-гейта); маркер `S11_R7_ARTIFACT_REVIEW_R1_DONE`
  — ТОЛЬКО последней строкой последнего write. CJK-грег после каждого write.
- Исполнять можно: `--reanalyze`, disk-only python-сниппеты на артефакте, чтения.
  Повторные прогоны модели ЗАПРЕЩЕНЫ.

## Sha-гейт (раздел 0, при несоответствии STOP)
- Артефакт `results/local_probe/s11_v3_probe_r7.json` sha16 `1a71942244b9c243`.
- Отчёт `docs/dynamic/S11_R7_REPORT.md` (проверь sha256sum и процитируй).
- Код `experiments/_audit_checks/s11_v3_probe_r7.py` `58fad5061d2d1c8e`; ТЗ `docs/TZ_S11_R7_GRAFT.md`
  `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7`.
- Лог `logs/S11/s11_v3_probe_r7.log` (22 машинные строки) + `/tmp/s11_r7_full.log` (wrapper, 35 строк).

## Чек-лист (каждый пункт — числом из файла, не из прозы)
1. Провенанс: meta.script_sha256 == sha16 кода на диске; tz_sha256 == sha ТЗ; pool48 sha; started/finished/wall
   согласуются с лог-строкой start (12:34:55) и wall в G7_9 (613.8).
2. Closure-цепочка: пересчитай по артефакту: n_docs_graft_ok=21 (<24 → CAND_LT24, Q_D), n_docs_qa_candidate=4
   (<24 → CAND_LT24, Q_A), closure=NO_CARRIER_BOTH. Проверь consistency: verdict.codes содержит ровно
   [CAND_LT24, CAND_LT24, BR_G] и closure соответствует T30 (обе оси NO_CARRIER).
3. Branch (г): published_effect undershoot 0.6326530612244898 ≥ 0.5 → BR_G; overshoot 0.0.
   Пересчитай shares из grafts.probes: n=49 — сколько проб с effect=True? under — сколько из них
   delta_A < floor_r? (пользуйся полями prob: success, effect, delta_A; floor_r=0.05).
4. Порядок next_step: (г) текст ДО (б); code_priority BR_G=0 опубликован.
5. Measure: n_positions=48, по 1 на док (docs 0..47); M/R/inf конечны; spot-check 1 позиции:
   R = mean_k(cej_k − ce0ctx) пересчитай по полям cej (список) и ce0ctx.
6. Seeds: 288 draws (48×6), collisions 0; ожидаемое C(288,2)/100003 ≈ 0.413 — 0 допустимо (запиши).
7. Gates: 12/12 True в артефакте; перепуск `--reanalyze` (G7_8 ok=True, diff 0.0) + полный gate_g7_7
   (отчёт существует, wording чист) — подтверди самостоятельно.
8. Deviations: D-1, D-2, D-3, D-4, D-7, D-9r, D-10, D-12 — сверь тексты с §7 ТЗ; D-5/D-6/D-8 отсутствуют —
   подтверди, что их условия не выполнены по артефакту (P_CAP 528 не достигнут: budget 288+288 < 528).
9. Числа отчёта: каждый количественный факт в docs/dynamic/S11_R7_REPORT.md сверь с артефактом
   (192/49/72, 0.6327/0.8367/0.875/0.9427, 21/4/20/4, 48, 5.36, 613.8, 288/0, 12/12). Отметь каждое
   совпадение/расхождение строкой.
10. Честность оговорок: (1) G7_8 на непустых контрастах не прогонялся реальными данными — верно по
    артефакту (оба контраста None)? (2) R4 NOTE про TZ:375 v4 и имя рана — сверь с ТЗ.
11. Crash-r1: артефакт crash в git (afe9ae0) — проверь `git show afe9ae0 --stat`; status=crash,
    error, script_sha r1 (f703c1c3) — совпадает с лог-строкой r1 в /tmp/s11_r7_full.log?
12. Маркер артефакта: `S11_V3_PROBE_R7_DONE` в артефакте и в лог-строке (последняя строка лога).

## Вердикт
`VERDICT: PASS|REVISE` (PASS = провенанс и все числа сходятся, closure-цепочка пересчитана,
отчёт не завышает артефакт, оговорки честны).
Файл: `docs/dynamic/S11_R7_ARTIFACT_REVIEW_R1.md`.
Финальный ответ: путь файла, его sha16, вердикт, счётчики, маркер.
