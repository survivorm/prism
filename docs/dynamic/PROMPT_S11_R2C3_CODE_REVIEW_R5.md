# PROMPT: S11 r2c.3 — code-ревью, РАУНД R5 (минимальный: фикс slug в T4-обёртке)

Раунды r1–r4 закрыты (r3/r4 = PASS). В r4 обёртка `tools/kaggle_s11_r2c_full.sh`
была зафиксирована на sha `652f24ec17a6d512` как «неизменённая». После запуска
основного T4-прогона найден и исправлен Операционный дефект:

**Инцидент (30.11):** Kaggle slugирует title notebook'а — фактический slug kernel
`prism-phi-s11-r2c-full-t4-bf16` (из URL push-лога: «Please check progress at
https://www.kaggle.com/code/voroninmichael/prism-phi-s11-r2c-full-t4-bf16»), а
обёртка поллила базовый `prism-phi-s11-r2c-full` (metadata id), который не резолвится
(status → «Permission denied», не QUEUED/RUNNING/COMPLETE). Kernel при этом РЕАЛЬНО
идёт (RUNNING); обёртка бы досидела 9.5 h и объявила S11R2C_T4_FAIL timeout, убив
живой прогон. Обёртка убита (kernel не пострадал — он на Kaggle), фикс применён,
обёртка перезапущена в режиме ожидания: «S11R2C_T4_WAIT (на Kaggle уже RUNNING) — жду
без ре-пуша», «state=RUNNING» — подтверждено лог-строкой /tmp/s11_main_t4.log.

Фикс (единственный файл: `tools/kaggle_s11_r2c_full.sh`, новый sha `e5cf67e0adf06d3c`):
1. Реальный slug: `PLOG=/tmp/kphi_s11r2c_full_push.log`; если лог есть (повторный
   запуск) — `AREF=$(grep -oP 'kaggle\.com/code/\K\S+' "$PLOG" | tail -1)`,
   `[[ -n "$AREF" ]] && REF="$AREF"` — ДО remote-BUSY-чека.
2. `WAIT_ONLY=${S11_R2C_WAIT_ONLY:-0}`: если remote уже RUNNING/QUEUED и
   WAIT_ONLY=1 → `SKIP_PUSH=1` (ждём, не ре-пушим); иначе — прежний BUSY exit 3.
3. После push: тот же grep из нового push-лога обновляет REF перед wait-циклом;
   путь push-лога унифицирован в "$PLOG" (был хардкод `/tmp/kphi_s11r2c_full_push.log`
   в 3 местах).
4. Сборка ячейки (assert SHA_STAGE) выполняется и в wait-only — как sanity-чек,
   что текущие файлы дают тот же stage-sha, что и у идущего kernel.

Чек-лист:
1. **Дифф**: только заявленные 4 пункта; логика ALREADY-чека (local FINAL), wait-цикла
   (DEADLINE, COMPLETE/ERROR), ok-check (NM_* аргументы), pull (2 попытки) —
   НЕ тронута.
2. **bash -n**: чистый.
3. **Поведение wait-only (реально, сейчас)**: `S11_R2C_WAIT_ONLY=1 bash
   tools/kaggle_s11_r2c_full.sh` — должен НАБЛЮДАТЬ (не убивать текущий лонч!):
   прогони с `timeout 90` и проверь, что вывод содержит «S11R2C_T4_WAIT (на Kaggle
   уже RUNNING)» ИЛИ «S11R2C_T4_BUSY» (оба допустимы — второй значит, что текущая
   обёртка уже пометила BUSY... нет: текущая обёртка идёт в wait-only, она не
   блокирует; повторный запуск также увидит RUNNING и тоже пойдёт в wait-only —
   это норм, дубль-поллинг безвреден; ВАЖНО: НЕ должно быть «pushed» строки и НЕ
   должно быть `kaggle kernels push` вызова — проверь `pgrep`/логи: push НЕ
   выполнялся (версия kernel осталась 1). Если в ходе проверки выполнился push —
   СРОЧНО STOP + запись в NOTES (это значит, SKIP_PUSH не сработал).
   После проверки убей СВОЙ тестовый процесс (pkill только по своему pid).
4. **Slug-парсинг**: `grep -oP 'kaggle\.com/code/\K\S+' /tmp/kphi_s11r2c_full_push.log
   | tail -1` → `voroninmichael/prism-phi-s11-r2c-full-t4-bf16`; совпадает с тем, что
   видно в `kaggle kernels status` (RUNNING).
5. **Нет побочных**: остальные файлы не менялись (pilot e7ae4e8348e38414, stage
   374f8ac2d74523a7, units b10565b5724a071c, merge db3c5e36fab7d733, машина
   f0acffdeb73acad2, чекер 7a2d2dd0fd7abf20, регрессия f28b02020a7f5a9e).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r5.md` (короткий, инкрементальный). Финал:
`VERDICT: PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы репо не менять; НЕ УБИВАЙ основной лонч
(s11_main_t4, pid из /tmp/run_one_s11_main_t4.pid) и НЕ пушай kernel; сомнение →
STOP + NOTES.
