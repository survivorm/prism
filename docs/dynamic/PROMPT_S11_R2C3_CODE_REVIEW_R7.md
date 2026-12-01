# PROMPT: S11 r2c.3 — code-ревью, РАУНД R7 (верификация NEW-MAJOR-1 + NEW-MINOR-1..3)

Раунд r6 (`S11_R2C3_CODE_REVIEW_r6.md`, REVISE) закрыл MAJOR-1/2 r5, но нашёл:
- **NEW-MAJOR-1**: ok-check (конъюнкция marker/errors/models/docs) НИКОГДА не сверял
  `stage_sha256_16` артефакта с локальным `$SHA_STAGE` — RESUME-ветка (MAJOR-2 r5)
  может перетянуть версию чужих исходников и объявить S11R2C_T4_OK rc=0.
- **NEW-MINOR-1**: RESUME-строка говорит «локального артефакта нет» даже когда он есть
  (только что отвергнут ALREADY-веткой).
- **NEW-MINOR-2**: `cp -a "$KDIR" "$KDIR.pushed"` при повторном push вкладывает каталог
  внутрь (`kdir.pushed/kdir/…`).
- **NEW-MINOR-3**: WAIT_ONLY проваливается в push на ERROR/CANCELED/любом неперечисленном
  статусе (allowlist не инвертирован).

Фикс (единственный файл: `tools/kaggle_s11_r2c_full.sh`, sha: r6-версия
`b248812fa47a9a92` → текущая `597fe0bfd739167f`):
1. ok-check: heredoc получает `"$SHA_STAGE"` как argv[5]; `stage_ok =
   d.get("stage_sha256_16") == sys.argv[5]`; в конъюнкцию `ok` добавлен `stage_ok`;
   print строки включает `stage_ok=`.
2. RESUME-строка: «remote COMPLETE, **валидного локального артефакта нет**, ref=…»
3. `rm -rf "$KDIR.pushed"` перед `cp -a "$KDIR" "$KDIR.pushed" 2>/dev/null || true`.
4. wait-only — инвертированный allowlist: `case "$RSTATE" in ""|*) WAIT_UNKNOWN
   exit 3; RUNNING|QUEUED) WAIT; COMPLETE) RESUME; esac`; default-ветка BUSY —
   отдельно (`WAIT_ONLY != 1 && RUNNING|QUEUED`).

Авторские замеры (проверь сам, не доверяй прозе):
- shim-матрица (/tmp/ktest, сим-`kaggle`; push НЕ вызывался НИКОГДА — shim_calls.log):
  WAIT_ONLY+ERROR → `S11R2C_T4_WAIT_UNKNOWN (статус ERROR: …)`; WAIT_ONLY+CANCELED →
  то же; WAIT_ONLY+DENIED (нечитаемый) → WAIT_UNKNOWN; WAIT_ONLY+RUNNING → WAIT,
  push пропущен, сборка выполнена; WAIT_ONLY+COMPLETE → RESUME → сразу pull.
- ok-check: фейк-артефакт со stage_sha256_16=deadbeef… → rc=1 (stage_ok=False);
  со своим sha → rc=0.
- Живой инстанс (pid 1056653, старая версия e5cf67e0, fd на «(deleted)»-inode) —
  не тронут, поллит корректный slug.

Чек-лист:
1. **Дифф b248812f → 597fe0bf**: только 4 пункта выше; ALREADY-чек, pull (2 попытки),
   CJK-гейт, dry-run, wait-цикл, PLOG/PUSHLOG логика — не тронуты.
2. **bash -n** чистый; **ok-check** на реальном артефакте (results/local_probe/
   s11_main_cpu_r2c.json — fp32, stage_sha256_16=4ca4ee2bfff5b6ba; но это ОДНО-
   модельный артефакт — models_ok=3 провалится; используй его ТОЛЬКО для проверки
   stage_ok-пополнения: сверь `stage_sha256_16` в файле с аргументом и выведи
   stage_ok; или собери фейк с 3 моделями — как в авторском замере).
3. **Шим-матрица по НОВОМУ файлу** (воспроизведи в /tmp): 6 статусов (DENIED,
   RUNNING, COMPLETE, ERROR, CANCELED, unknown) × (WAIT_ONLY=1) → push_calls=0
   ВСЕГДА; WAIT_ONLY+RUNNING/COMPLETE дают WAIT/RESUME соответственно; default+
   RUNNING → BUSY rc=3; default+COMPLETE → push (прежнее поведение default-режима
   — НЕЧТО НЕ МЕНЯТЬ, проверь что default+COMPLETE действительно идёт в push по
   shim-логу: это ожидаемо и допустимо — default-режим = «свежий запуск»).
4. **Живой инстанс**: pid 1056653 жив, fd на (deleted)-inode, /tmp/s11_main_t4.log
   state=RUNNING. НЕ убивай.
5. **Slug-инцидент**: `grep -oP 'kaggle\.com/code/\K\S+' /tmp/kphi_s11r2c_full_push.log
   | tail -1` = voroninmichael/prism-phi-s11-r2c-full-t4-bf16; `kaggle kernels status`
   по нему → RUNNING (не сменился).
6. **Нет побочных**: остальные файлы не менялись (pilot e7ae4e8348e38414, stage
   374f8ac2d74523a7, units b10565b5724a071c, merge db3c5e36fab7d733, машина
   f0acffdeb73acad2, чекер 7a2d2dd0fd7abf20, регрессия f28b02020a7f5a9e).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r7.md` (короткий: F-NEW-MAJOR-1 /
F-NEW-MINOR-1..3 → RESOLVED|NOT-RESOLVED + новые, если есть). Финал: `VERDICT:
PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы репо не менять; НЕ УБИВАЙ pid 1056653; реального
`kaggle kernels push` быть НЕ должно (только shim); сомнение → STOP + NOTES.
