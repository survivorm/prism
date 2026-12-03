Ты — внешний ревьюер кода в /home/survivor/work/prism. Реплай R2: повторная проверка правок после
`S11_R7_CODE_REVIEW_R1.md` (ТВОЙ объект R1, sha16 732e38e2) + МОТИВИРОВАННОГО ответа
`docs/dynamic/S11_R7_CODE_REVIEW_ANSWERS.md`. Disk-only; модель НЕ грузить.

## ОГРАНИЧЕНИЯ (жёсткие)
- Сообщения ≤1500 символов; файл ревью писать ЧАСТЯМИ с самого начала (скелет после sha-гейта).
- Маркер `S11_R7_CODE_REVIEW_R2_DONE` — ТОЛЬКО последней строкой последнего write при VERDICT.
- Tool-вызовов ≤ 22. Исполнять разрешено: `--self-check`, `--reanalyze /tmp/s11_r7_smoke3_artifact.json
  --reanalyze-out /tmp/rr2.json`, короткие disk-only python-сниппеты, импорт-модуля вызовы функций.
- CJK в русские фразы не вставлять; после каждого write self-check файла грегом иероглифов.

## Sha-гейт (раздел 0 в файл)
- Код: `experiments/_audit_checks/s11_v3_probe_r7.py` префикс `ac33857a08176a4e`.
- ТЗ: `docs/TZ_S11_R7_GRAFT.md` `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7`.
- Ответ: `docs/dynamic/S11_R7_CODE_REVIEW_ANSWERS.md`; смоук: `/tmp/s11_r7_smoke3_artifact.json`.

## Предмет проверки (по пунктам ответа; numbers-first)
1. MAJOR-2 закрыт: `far_candidates_for_probes` — фильтра n_cand нет; `grafts.probe_selection` в
   смоуке3 (doc0: n_far_total=25, n_valid=24, n_identical_excluded=1 (j=180), n_dropped_by_cap=20);
   GRAFT_RULE_DOC без n_cand, graft_rule_sha пересчитан (сверь сам sha(GRAFT_RULE_DOC)).
2. MAJOR-1: проверь ВЫЗОВАМИ: next_step7(["CAND_LT24","BR_G"]), (["CAND_LT24","BAND_EMPTY","BR_G"]),
   (["CAND_LT24","BR_V"]), (["GRAFT_EMPTY","BAND_EMPTY"]) — порядок текстов и дедуп;
   verdict.code_priority в смоуке3 (BR_V=0); G7-8 сверяет next_step (код ~1030).
   Затем ВЫСКАЖИСЬ по аргументу отказа (ТЗ ~473 строка (б) «ЛЮБОЙ вопрос»; ~486-488 абзац
   «конкатенация по возрастанию приоритета кода»): ПРИНИМАЕШЬ ли интерпретацию «приоритет =
   порядок в композиции» — да/нет с цитатой; если НЕТ — формулируй, какое предложение ТЗ требует
   удаления (и укажи, что удаление конфликтует со строкой (б) при второй оси).
3. MINOR: tonting7/_recount_P отсутствуют (grep), ветка P>P_CAP → early_stop7(["P_CAP"]) (прочитай
   путь до early_stop7: ctx готов? статус/артефакт корректны?); D-7 всегда, D-10 при NO_CARRIER,
   D-10a нет; seed_collisions — значения (пересчитай вручную для смоука3: base 18 рисуев по формуле
   pick_base7, сверь n_draws/n_unique/n_collisions с артефактом).
4. Регресс: `--self-check` (ожидание 71 PASS, таблица /tmp/s11_r7_selfcheck_artifact.json),
   `--reanalyze` смоука3 (G7_8 ok=True, next_step участвует), pyflakes (0 F-предупреждений).
5. Остаточные риски: что в изменённом коде (diff e95e76bb→ac33857a) могло сломать ПУТЬ ПОЛНОГО
   прогона (не смоук): подписи/возвраты phase_graft_scan (6 значений), artifact schema (§4),
   reanalyze-идемпотентность при непустых парах (сможешь проверить только синтетически — скажи,
   если не проверял).

## Вердикт
`VERDICT: PASS|REVISE` (PASS — если оба MAJOR закрыты или отказ по MAJOR-1 принят, MINOR закрыты,
регресс чист). MAJOR/MINOR/NOTE списком. Файл: `docs/dynamic/S11_R7_CODE_REVIEW_R2.md`.
Финальный ответ: путь, sha16, вердикт, счётчики, маркер.
