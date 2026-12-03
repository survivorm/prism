# Внешнее ревью R2 — АРТЕФАКТ SB3a: верификация 3 MINOR-фиксов R1

Роль: независимый ревьюер (ты автор R1, `docs/dynamic/SB3A_ARTIFACT_REVIEW_R1.md`, VERDICT PASS).
Твои 3 MINOR закрыты; перепуск `--analyze` (диск-онли) на финальном коде. Краткая проверка.

## Читай
- `results/E16s/sb3a_layers.json` — новый финал: sha256 `c628e00f7460aee3136a0eadb42c77fe4780dffda4fd0069c32121db3a33fd8f`
- `docs/dynamic/SB3A_ARTIFACT_REVIEW_R1.md` — твой R1
- `experiments/e16/e16s_sb3a_layers.py` — sha256 `f8bd7fee44659e3fc3ceb86a2c2e167721ed626302ba3b72248eedf5dae78dbb` (если не совпадает — FAIL, маркер всё же)
- `logs/E16s/e16s_sb3a_layers_r1.log` — финальный сегмент (01:37–01:42, rc=0, E16S_SB3A_DONE)
- предыдущий верифицированный артефакт: `65f86508…` (на диске его больше нет — пересоздан;
  копия для сравнения — `/tmp/sb3a_layers_prev.json`)

## Проверки
1. **MINOR 1 (trackio_run):** `manifest.trackio_run` = фактический ok-ран
   (`exp111_e16s_sb3a_layers_r1_analyze`); в trackio DB (`.trackio/`, если читается) этот ран —
   status=ok.
2. **MINOR 2 (started_at):** `meta.started_at` = старт прогона (main), не момент вызова
   analyze; `t_s` и `finished_at − started_at` — согласованы (±несколько с).
3. **MINOR 3 (stage в канон-логе):** строки `stage grams` / `stage profile` (и эквиваленты)
   есть в `logs/E16s/e16s_sb3a_layers_r1.log` (не только в /tmp-дубле).
4. **Числа идентичны R1-артефакту:** сравни JSON-поля `layers, candidates, gates, checks,
   diagnostics, maps, claim` нового (c628e00f) и `/tmp/sb3a_layers_prev.json` (65f86508) —
   должны совпасть ТОЧНО (disk-only детерминизм). Пересчитай 1–2 тождества (rescue_disk l=1,
   r2_loo l=24) из пофолдовых SSE нового артефакта (≤1e-9).
5. **Провенанс нового:** script_sha == script_sha_start; tz_sha256 == `f574e0ac…` (TZ r4);
   log_md5 — пересчёт префикса (как в R1); store `e0bc8a39…`; маркер в логе.
6. **Дополнительно (из R2-B):** `results/E16s/sb3a_map_l23.pt` удалён (устаревшая карта
   битого прогона); `sb3a_selfcheck_r1.json` несёт `script_sha`.

## Формат (ФАЙЛ: `docs/dynamic/SB3A_ARTIFACT_REVIEW_R2.md`)
- Шапка: файлы + sha.
- `VERDICT: PASS | REVISE | FAIL`.
- `[ЗАКРЫТ n]` / `[НЕЗАКРЫТ n]` по MINOR 1–3 + [ЧИСЛА] + [ПРОВЕНАНС].
- Итог 1 строка.
- Пиши файл целиком одним write (задача маленькая), финальный ответ ≤ 3 строки + маркер.
- ПОСЛЕДНЯЯ СТРОКА файла И вывода: `SB3A_ARTIFACT_REVIEW_R2_DONE`.
## Ограничения
- Писать только в `docs/dynamic/SB3A_ARTIFACT_REVIEW_R2.md`. Прогон не запускать, git не трогать.
