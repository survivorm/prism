Ты — внешний ревьюер кода в /home/survivor/work/prism. R4: ревью КРАШ-ФИКСА кандидата запуска
(полный прогон на R3-объекте f703c1c3 упал с KeyError; кандидат = `58fad5061d2d1c8e`).
Disk-only; модель НЕ грузить; в /data не ходить.

## ОГРАНИЧЕНИЯ
- Сообщения ≤1500 симв.; файл писать ЧАСТЯМИ (скелет после sha-гейта); tool-вызовов ≤ 14.
- Маркер `S11_R7_CODE_REVIEW_R4_DONE` — ТОЛЬКО последней строкой последнего write при VERDICT.
- CJK-грег после каждого write. Разрешено исполнять: `--self-check`, короткие disk-only сниппеты,
  чтение артефактов; повторный запуск модели/прогонов ЗАПРЕЩЁН (смоук-артефакт дан).

## Sha-гейт (раздел 0)
- Код `experiments/_audit_checks/s11_v3_probe_r7.py` префикс `58fad5061d2d1c8e`.
- ТЗ `docs/TZ_S11_R7_GRAFT.md` `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7`.

## Предмет
1. Краш-механизм: подтверди по логу `/tmp/s11_r7_full.log` (Traceback, KeyError 186, строка 1551
   старой ревизии) и по коду, что причина — dict doc->list вместо per-doc списка; проверь, что
   других потребителей `ctx["A_by_doc"]` с той же ошибкой не осталось (grep A_by_doc).
2. Фикс: только `ctx["A_by_doc"][d]` в вызове + battery +3 (74) + RUN_NAME/RUN_REVISION→r2.
   `git diff afe9ae0^..afe9ae0 -- experiments/_audit_checks/s11_v3_probe_r7.py` — посторонних правок нет?
3. Валидация фиксов фактом: `/tmp/s11_r7_smoke5_artifact.json` (12 док, success=9):
   selection.pairs_q_a_prime принятая 1 (doc5 185/184 ds=1, A_base_b опубликован),
   pairs_q_d_prime принятые 3 (doc11), support n_docs_qd=1/n_docs_qa_candidate=1,
   суб-статусы GRAFT_EMPTY/CAND_LT24, closure NO_CARRIER_BOTH — пересчитай support по полям сам.
   Пересесть `--reanalyze /tmp/s11_r7_smoke5_artifact.json --reanalyze-out /tmp/r4re.json` (G7_8?).
4. Имя рана r2: тривиальность/учёт дубля trackio; TZ-буква «expS11_probe_r7_r1» — это имя ПЕРВОГО
   запуска по правилу именования с ревизией; возражение «отклонение от ТЗ» принимается только если
   ТЗ фиксирует неизменность имени на все релончи (прочитай абзац и скажи да/нет).
5. Регресс: `--self-check` 74 PASS, pyflakes 0, CJK-грег кода.
6. Crash-канал: `results/local_probe/s11_v3_probe_r7.json` status=crash, error, script_sha r1-объекта;
   сверь, что фикс не сломал crash_artifact (не менялся).

## Вердикт
`VERDICT: PASS|REVISE` (PASS = фикс точный, факт-валидация есть, регресс чист, посторонних нет).
Файл `docs/dynamic/S11_R7_CODE_REVIEW_R4.md`. Финальный ответ: путь, sha16, вердикт, маркер.
