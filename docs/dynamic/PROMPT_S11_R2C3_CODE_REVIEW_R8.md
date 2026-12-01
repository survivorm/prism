# PROMPT: S11 r2c.3 — code-ревью, РАУНД R8 (фикс NEW-MAJOR-2: гейт по реальным полям)

Раунд r7 (`S11_R2C3_CODE_REVIEW_r7.md`, REVISE) закрыл все r6-находки, но нашёл:
- **NEW-MAJOR-2** (pre-existing): ok-check требовал `done_marker == "S11_DONE"`,
  ALREADY — `platform == "cuda:bf16"`, но артефакт стадии (`phi_lib.run_stage`/
  `Stage.finish`) НИ ОДНОГО ИЗ ЭТИХ ПОЛЕЙ не пишет: маркер — только в stdout
  (`print(self.marker)`), полей done_marker/platform в `self.out` нет. Замерено на
  реальном T4-артефакте (основной прогон, 02:23): pull прошёл, ok-check →
  `S11R2C_T4_FAIL json_invalid: marker=None …`, RUN_RC=1 — полная согласованная
  выборка помечена FAIL из-за отсутствующего поля. ALREADY никогда не срабатывал
  (plat=/mark= пусты) → default-перезапуск пушил бы второй прогон.
- **NEW-MINOR-4**: ok-check не сверял «платформу», хотя ALREADY сверял (несогласованность
  в одном файле).

Решение автора (вариант из r7: «переписать гейт на фактические поля»): стадия и
phi_lib НЕ меняются (статусы/правила не двигаются задним числом; артефакт основного
прогона привязан к stage_sha256_16 4ca4ee2bfff5b6ba). Обёртка (единственный файл,
sha: 597fe0bfd739167f → **4de2f6c5fa0b8428**):
1. Функция `artifact_ok <json> <nm_g> <nm_o> <nm_s> <sha_stage>` — один гейт для
   ALREADY и post-pull. Конъюнкция: `ok is True and data_ok is True` (finish/
   run_stage), `truncated is False`, `errors in ({}, None)`, `device == "cuda"`,
   3 модели, `n_docs_r2c == NM_*` по моделям, `stage_sha256_16 == sha_stage`
   (NEW-MAJOR-1 r6 сохраняется). print-строка: ok/data_ok/truncated/device/errors/
   r2c_docs/stage_sha/stage_ok.
2. ALREADY: `if artifact_ok "$FINAL" … >/dev/null 2>&1; then S11R2C_T4_ALREADY; exit 2`
   (старая ARTSHA/PLAT/MARK-проверка удалена).
3. post-pull: `CHK=$(artifact_ok "$JSON" …) || { S11R2C_T4_FAIL json_invalid: $CHK; exit 1; }`.
4. NEW-MINOR-4 закрыт через `device == "cuda"` (реальное поле стадии; артефакт
   cpu-fp32 теперь FAIL и в ALREADY, и в ok-check).
5. Шапка: описание гейта обновлено; «done_marker S11_DONE — только в stdout
   (kernel log)».

Замеры автора (проверь сам):
- `bash tools/kaggle_s11_r2c_full.sh` (реальный локальный FINAL = T4-артефакт
  results/kaggle_out/phi-s11r2c/results/theory_phi/s11r2c.json) →
  `S11R2C_T4_ALREADY 60aa0de19228dfd3` (rc=2) — без push, без pull.
- На артефакте: ok=True, data_ok=True, truncated=False, device=cuda, errors={},
  r2c_docs={26,40,40}, stage_sha256_16=4ca4ee2bfff5b6ba.
- Реальные поля стадии подтверждены в коде: phi_lib.py run_stage (data_ok) +
  Stage.finish (ok/duration/finished_at, маркер в stdout) + Stage.__init__
  (device/truncated/errors/stage_sha256_16).

Чек-лист:
1. **Дифф 597fe0bf → 4de2f6c5**: только 5 пунктов; wait-only allowlist (r6/r7),
   PUSHLOG/PLOG, RESUME, wait-цикл, CJK-гейт, dry-run, pull — не тронуты.
2. **bash -n** чистый.
3. **ALREADY на реальном артефакте**: `timeout 120 bash tools/kaggle_s11_r2c_full.sh`
   → `S11R2C_T4_ALREADY`, rc=2, push_calls=0 (шим не нужен — реальный FINAL на месте;
   но статус kernel при этом не опрашивается — проверь, что запуск вылетел ДО
   remote-опроса: в логе только строка ALREADY).
4. **Гейт дискриминирует** (синтетика на /tmp, полей достаточно):
   - ok=True data_ok=True truncated=False device=cuda 3 модели 26/40/40 sha свой → OK;
   - data_ok=False → FAIL; truncated=True → FAIL; device=cpu → FAIL (NEW-MINOR-4);
   - errors={"m":"x"} → FAIL; sha чужой → FAIL (stage_ok); 2 модели → FAIL.
5. **Живой инстанс**: pid 1056653 МЁРТВ (02:23 RUN_RC=1 — это ожидаемо: старый
   ok-check с marker=None; данные целы, артефакт перетянут локально). Проверь, что
   НЕТ живых инстансов обёртки (pgrep) — и не запускай новых.
6. **Slug**: PLOG цел (URL …-t4-bf16 на месте); `kaggle kernels status` → COMPLETE.
7. **Нет побочных**: остальные файлы не менялись (pilot e7ae4e8348e38414, stage
   374f8ac2d74523a7, units b10565b5724a071c, merge db3c5e36fab7d733, машина
   f0acffdeb73acad2, чекер 7a2d2dd0fd7abf20, регрессия f28b02020a7f5a9e).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r8.md` (короткий: F-NEW-MAJOR-2 /
F-NEW-MINOR-4 → RESOLVED|NOT-RESOLVED + новые, если есть). Финал: `VERDICT:
PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы репо не менять; реального `kaggle kernels push`
быть НЕ должно; сомнение → STOP + NOTES.
