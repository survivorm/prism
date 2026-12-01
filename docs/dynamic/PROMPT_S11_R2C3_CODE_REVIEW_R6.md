# PROMPT: S11 r2c.3 — code-ревью, РАУНД R6 (верификация MAJOR-1/2 в T4-обёртке)

Раунд r5 (`S11_R2C3_CODE_REVIEW_r5.md`, VERDICT: REVISE) нашёл два MAJOR в
`tools/kaggle_s11_r2c_full.sh` (тогдашний sha e5cf67e0adf06d3c):
- **MAJOR-1**: WAIT_ONLY=1 не защищал от НЕЧИТАЕМОГО статуса (RSTATE="" — как раз
  сценарий неверного slug) — управление проваливалось в push; плюс push-redirect в
  тот же PLOG, что источник slug'а → неудачный push затирал URL (самоусиление).
- **MAJOR-2**: WAIT_ONLY=1 + remote COMPLETE без локального артефакта → пуш новой
  версии (второй 9 h прогон) вместо перетягивания готового output.
Миноры r5: MINOR-1 (текст «сборка и push пропущены» при фактической сборке), MINOR-2
(рекомендация снапшота KDIR после пуша), MINOR-3 (ref=$REF в WAIT-строке), MINOR-4
(KDIR без lock — параллельные инстансы; не фиксировано, задокументировано), MINOR-5
(pre-existing, не фиксировалось).

Фикс применён (новый sha `b248812fa47a9a92`, единственный файл —
tools/kaggle_s11_r2c_full.sh):
1. `S11R2C_T4_WAIT_UNKNOWN`: `if [[ "$WAIT_ONLY" == "1" && -z "$RSTATE" ]]; then
   echo ...; exit 3; fi` (перед BUSY-веткой) — MAJOR-1.
2. `PUSHLOG=/tmp/kphi_s11r2c_full_last_push.log`: push-redirect в PUSHLOG;
   `cat "$PUSHLOG" > "$PLOG"` ТОЛЬКО по факту успеха — URL не затирается. MAJOR-1.
3. `S11R2C_T4_RESUME`: `if [[ "$RSTATE" == "COMPLETE" && "$WAIT_ONLY" == "1" ]]; then
   SKIP_PUSH=1; SKIP_WAIT=1; fi`; wait-цикл обёрнут `if SKIP_WAIT ... else ... fi`
   (NEW="COMPLETE" при skip). MAJOR-2.
4. MINOR-1: текст «push пропущен (сборка выполнена как sanity-чек), kernel уже
   $RSTATE, ref=$REF»; MINOR-3: ref=$REF в WAIT/BUSY/RESUME строках; MINOR-2:
   `cp -a "$KDIR" "$KDIR.pushed"` после успешного пуша.
5. Убран мёртвый `cp "$JSON" "$FINAL"` (JSON и FINAL — один путь; сам-cp ломал бы
   хвост).
ВАЖНО: замена файла выполнена через rename (mv) — живой инстанс (pid 1056653,
запущен 01:44:30 от версии e5cf67e0...) держит fd на старом inode и продолжает
поллить корректный slug (PLOG парсился до пуша; tail-секция pull у обоих версий
идентична). Проверь это как часть чек-листа.

Чек-лист:
1. **Дифф e5cf67e0 → b248812f**: только заявленные 5 пунктов; ALREADY-чек, ok-check
   (NM_*), pull (2 попытки), CJK-гейт, dry-run — не тронуты.
2. **bash -n**: чистый.
3. **Живой инстанс**: pid 1056653 (bash tools/kaggle_s11_r2c_full.sh) жив, в цикле
   (sleep 120 / kaggle status); `ls -l /proc/1056653/fd/` — fd на script указывает на
   старое inode (deleted) — подтверждение rename-свапа; последний state в
   /tmp/s11_main_t4.log = RUNNING. НЕ убивай его.
4. **Ветки (shim-тесты, как в r5 §3, но по НОВОМУ файлу)** — воспроизведи в /tmp
   (песочница с сим-кaggle; push НЕ должен вызываться НИКОГДА):
   - WAIT_ONLY+нечитаемый статус → S11R2C_T4_WAIT_UNKNOWN, rc=3, push=0;
   - WAIT_ONLY+RUNNING → S11R2C_T4_WAIT (+ref), push=0, сборка выполнена;
   - WAIT_ONLY+COMPLETE (без локального FINAL) → S11R2C_T4_RESUME, push=0,
     SKIP_WAIT (идёт сразу к pull);
   - default+RUNNING → S11R2C_T4_BUSY rc=3 (неизменно);
   - PLOG-целостность: после симуляции НЕУДАЧНОГО пуша (shim rc=1) PLOG не
     изменился (URL на месте) — проверь checksum'ом до/после.
5. **Slug-инцидент закрыт**: `grep -oP 'kaggle\.com/code/\K\S+'
   /tmp/kphi_s11r2c_full_push.log | tail -1` → voroninmichael/prism-phi-s11-r2c-full-t4-bf16
   = тот же, что в `kaggle kernels status` (RUNNING).
6. **Нет побочных**: остальные файлы не менялись (pilot e7ae4e8348e38414, stage
   374f8ac2d74523a7, units b10565b5724a071c, merge db3c5e36fab7d733, машина
   f0acffdeb73acad2, чекер 7a2d2dd0fd7abf20, регрессия f28b02020a7f5a9e).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r6.md` (короткий, инкрементальный:
F-MAJOR-1/F-MAJOR-2/F-MINOR-1..3 → RESOLVED|NOT-RESOLVED + новые, если есть).
Финал: `VERDICT: PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы репо не менять; НЕ УБИВАЙ pid 1056653 и НЕ
пушай kernel (push в shim-тестах — только сим, реального `kaggle kernels push`
быть НЕ должно — проверяй pgrep/логи после тестов); сомнение → STOP + NOTES.
