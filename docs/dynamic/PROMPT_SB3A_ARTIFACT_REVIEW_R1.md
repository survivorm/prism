# Внешнее ревью R1 — АРТЕФАКТ: E16s SB3a (`results/E16s/sb3a_layers.json` + код)

Роль: независимый ревьюер. Проверяешь (а) согласованность АРТЕФАКТА с ТЗ, (б) провенанс и
диск-онли воспроизводимость, (в) код `experiments/e16/e16s_sb3a_layers.py`. Запускать
`--analyze` НЕ надо — пересчёты делай вручную (python) по числам артефакта.

## Читай (в этом порядке)
1. `docs/TZ_E16S_SB3A.md` (r4, sha256 `f574e0acb51939f8b7c5fb65ad7c8c381155743484619f544d4ae5d6bea4cee9`) — спека.
2. `results/E16s/sb3a_layers.json` (sha256 `65f86508cc3c4e1a11073f09d07ad0fad5d01e77ce670138d673231c4ffda8aa`) —
   артефакт (meta/gates/checks/layers/maps/candidates/diagnostics/claim/manifest).
3. `logs/E16s/e16s_sb3a_layers_r1.log` — лог (история 6 прогонов: краши + 2 disk-only reanalyze;
   финальный 01:00–01:05 rc=0, E16S_SB3A_DONE).
4. `experiments/e16/e16s_sb3a_layers.py` (sha256 `2f4f0c71bacf8699863d180f56abc570772f38c1714d04839a59760c3f987087`) —
   код (сверка «число артефакта ↔ строка лога ↔ формула»).
5. `results/E16s/sb3a_selfcheck_r1.json` — self-check (24 chk, все ok).
6. Манифест экстракции `/data/e16s_sb3a/sb3a_layers_manifest.json` (если доступен).

Важно: в логе 2 «неверных» analyze-прогона (00:20 — до фикса sse_gramm-трансп-бага; 00:06 и до
того — краши). Числа интерпретируются ТОЛЬКО из финального артефакта (65f86508) и финального
лога-прогона. Промежуточные артефакты пересозданы — это нормально (диск-онли reanalyze).

## Обязательные пересчёты (вручную, из артефакта — диск-онли, без стора)
1. **rescue_disk(l)** = `1 − Σ sse_loo_by_fold / Σ sse_identity_by_fold` — для всех 25 слоёв,
   расхождение с полем `rescue_disk` ≤ 1e-9 (алгебраическое тождество).
2. **r2_loo(l)** = `1 − Σ sse_loo_by_fold / (rms_F² · n_pos · d)` — ≤ 1e-9.
3. **rescue_disk_se(l)** = `sd/√8` по пофолдовым `1 − sse_loo_k/sse_identity_k` — ≤ 1e-9.
4. **Отбор §3**: воспроизведи правило на `rescue_disk` всех 25 слоёв (3 диапазона,
   коллизия 24, tie→меньший l) и сверь с `candidates.s` + `collisions` + `rescue_disk_rank`.
5. **Карты**: `maps` — ровно 3 кандидата + l=24, 4 записи; `sha256` пересчитать (файлы
   `results/E16s/sb3a_map_l*.pt`), `shape [1024,1024]`, `dtype float32`.
6. **Гейты**: все 7 `ok=true` (или обоснованный STOP); `gates.*.rule` — правило, `values` — числа;
   `h24_f/h24_q` ≤ 1e-3; `power.min` ≥ 2000.
7. **Числа лога ↔ артефакт**: для 3 слоёв на выбор (0, средний, 24) строка `l=..` в логе
   совпадает с полями артефакта (rel_gap, r2_loo, rescue_disk — до 5e-5).
8. **P-checks**: `checks.round` ≤ 2e-3? `checks.fp16_effect` ≤ 5e-4? `curve.rescue_disk_neg_l`
   — реально отрицательные? deviations в meta согласованы с checks.
9. **Провенанс**: `script_sha == script_sha_start` (код не менялся во время прогона);
   `tz_sha256` сверить с файлом ТЗ; `manifest.log_md5` — md5 лога НА МОМЕНТ ЗАПИСИ (note в
   manifest); `store.sha256` и размер ~3.1 ГБ; `trackio_run` = `exp111_e16s_sb3a_layers_r1`.
10. **Метка**: `claim.status = DIAGNOSTIC_NO_VERDICT` (прибор не даёт метки — сверь, что в
    артефакте нет меток-вердиктов, только Status карточки).
11. **Запрет смешения шкал**: нигде в артефакте/коде порог c1 (0.02/0.01) не применяется к
    `rescue_disk` (grep кода).

## Формат ответа (ФАЙЛ: `docs/dynamic/SB3A_ARTIFACT_REVIEW_R1.md`)
- Шапка: что и по каким sha читал.
- `VERDICT: PASS | REVISE | FAIL`.
- `[MAJOR] n:` — число/правило/провенанс не сходятся или нарушен ТЗ.
- `[MINOR] n:` — не меняет результат.
- `[ПЕРЕСЧЁТ n]` — результат п.1–5 с расхождениями (числа!).
- Итог: 1–3 строки.
- ПОСЛЕДНЯЯ СТРОКА файла и вывода: `SB3A_ARTIFACT_REVIEW_R1_DONE`.

## Ограничения
- Писать только в `docs/dynamic/SB3A_ARTIFACT_REVIEW_R1.md`. Прогон не запускать, git не
  трогать, ничего не «чинить».
- Числа — только из файлов. Сомнение → [MINOR] с вопросом.
- Если артефакта нет или status != ok → `VERDICT: FAIL` + причина (это результат, не ошибка
  ревью), маркер пиши.
