# Задача исполнителю: AT8_5/AT8_5b — фикс трёх блокеров дельта-ревью R2 и перепуск claim'ов

Ты исполнитель в `/home/survivor/work/prism`. Работа — по файлам, без вопросов архитектору;
сомнение → STOP и запись в `docs/dynamic/AT8_5_R2B_EXEC_NOTES.md`.

## Вход (прочитать обязательно)

- Ревью: `docs/dynamic/AT8_5_AT8_5B_REVIEW_R2.md`, раздел «Блокеры» (РБ1, РБ2, РБ3) и
  «Уточняющие». Читай целиком, но править обязан именно блокеры.
- Код: `experiments/at8/AT8_5.py`, `experiments/at8/AT8_5b.py`.
- Тесты: `experiments/at8/validate_at8_5_machine.py`, `experiments/at8/validate_at8_5b_machine.py`.
- ТЗ: `docs/TZ_AT8_5.md`, `docs/TZ_AT8_5b.md` (эти файлы уже финальны — **не менять**, кроме
  §10-revision-записей по итогам, см. шаг 5).

## Шаг 1. РБ1 — `NameError: got_sha` в `AT8_5.main`

`AT8_5.py:569` передаёт `got_sha` (имя параметра `write_instrument_defect`), а локаль в `main`
называется `got` (`AT8_5.py:537`). Исправить на `got`. Заодно в `AT8_5b.py` убрать двойную
префиксацию `"S2: S2:"` в reason (см. ревью, РБ1 в конце).

**Тест (обязателен, исполнение ветки, не чтение):** в `validate_at8_5_machine.py` добавить
кейс `instrument_defect_builderror`, который:
1. копирует `results/AT8/AT8_3_LOCALIZATION_store.json` в `tempfile.mkdtemp()`;
2. портит копию так, что `build()` пропускает док → `compute()` бросает `BuildError`
   (например у `chat_0` срезать хвост `series.n2.loop.ce` на 40 значений);
3. подменяет модульные пути `A5.STORE/A5.OUT/A5.MANIFEST/A5.LOG` на tmp-каталог,
   вызывает `A5.main()` и проверяет: `main() == 1`, файл `OUT` создан, `verdict ==
   "INSTRUMENT_DEFECT"`, в `gates` есть `gate_fail`;
4. восстанавливает исходные пути и удаляет tmp.
Аналогичный кейс для `AT8_5b` (там путь работает, но тест фиксирует поведение).

## Шаг 2. РБ2 — `doc_geometry` бросает `ValueError` мимо claim

В `AT8_5.main` вызов `doc_geometry(store)` стоит вне защиты: при `D != T-cut-1` процесс
умирает без claim. Сделать как в `AT8_5b`/§5 ТЗ: проверка пишется в `problems`, а не
бросается (`doc_geometry` получает аргумент `problems` или `strict=False`; при несоответствии
док **отбрасывается с записью** в `problems`, дальше срабатывает существующая ветка
`problems → INSTRUMENT_DEFECT`).

**Тест:** `instrument_defect_geometry` — тот же tmp-стор, `chat_0.D := 999`; ожидание:
`main() == 1`, claim `INSTRUMENT_DEFECT`, reason содержит `S2`.

## Шаг 3. РБ3 — `tz_sha256` claim'ов не соответствует ни одной версии ТЗ в git

Причина: ТЗ правился после прогона r2.2/r3. Лечение: **после** шагов 1–2 (когда ТЗ уже
заморожено) перепустить обе машины disk-only, без перепуска стора:

```
setsid nohup ./run_one.sh at8_5_r23 "python3 experiments/at8/AT8_5.py" &
setsid nohup ./run_one.sh at8_5b_r4 "python3 experiments/at8/AT8_5b.py" &
```
(можно последовательно; обе ~5–10 с). Перед прогоном: `SUBREV` в `AT8_5.py` → `"r2.3"`,
в `AT8_5b.py` → `"r4"`.

**Обязательная приёмка шага 3:**
- `claim.tz_sha256 == sha256(docs/TZ_AT8_5*.md)` — проверить `sha256sum`;
- сохранить старые claim'ы в `/tmp/at8_5_prev.json`, `/tmp/at8_5b_prev.json` ДО прогона и
  сравнить после: все верхнеуровневые поля обязаны совпасть, кроме `wall_s`, `started_at`,
  `finished_at`, `tz_sha256`, `machine_subrevision`, `script_sha256`, `store_sha256`.
  Любое иное расхождение — **STOP + отчёт** (не «объяснять», а сообщать).
- вердикты обязаны остаться: AT8_5 `CE_INCONSISTENT_ACROSS_DOSES`, AT8_5b
  `CE_LOCALIZED_FINITE · UNDETERMINED`; s3 = `14/16`.

## Шаг 4. Само-аудит кода ДО прогона

Пройди по `AGENTS.md` чек-лист 1–10 по своим правкам и запиши в
`docs/dynamic/AT8_5_R2B_SELFAUDIT.md`: пункт → что проверено → результат (файл:строка).
Особое: п.3 (каскад — все потребители `doc_geometry`, `write_instrument_defect`),
п.4 (json-санитайз), п.9 (мёртвые параметры).

## Шаг 5. Записи о ревизии

В `docs/TZ_AT8_5.md` §10 добавить запись `- **r2.3** ...` (что изменено: РБ1/РБ2, прогон,
`tz_sha256` валиден, вердикт не изменился, sha claim). То же в `docs/TZ_AT8_5b.md` §10 —
`- **r4** ...`. Ничего другого в ТЗ не переписывать (иначе снова разъедется `tz_sha256`;
порядок: правку §10 делать ДО прогона шага 3).

## Шаг 6. Проверки перед отчётом

```
python3 experiments/at8/validate_at8_5_machine.py    # ожидается: all N проверок: PASS
python3 experiments/at8/validate_at8_5b_machine.py   # ожидается: all N проверок: PASS
grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" experiments/at8/AT8_5.py experiments/at8/AT8_5b.py experiments/at8/validate_at8_5_machine.py experiments/at8/validate_at8_5b_machine.py docs/TZ_AT8_5.md docs/TZ_AT8_5b.md docs/dynamic/AT8_5_R2B_SELFAUDIT.md
```
CJK-гейт обязан быть пустым (0 совпадений). Ничего не коммить — коммит делает архитектор.

## Отчёт

Файл `docs/dynamic/AT8_5_R2B_EXEC_REPORT.md`:
1. что изменено (файл:строка → до/после);
2. результат каждого теста (вывод строкой);
3. сравнение claim'ов до/после (список расхождений, ожидаемо — только 7 разрешённых полей);
4. sha256 новых claim'ов и `tz_sha256`;
5. вердикты и s3.

Последняя строка ответа И файла-отчёта: `AT8_5_R2B_DONE`.

## STOP-условия

- Не трогать сторы `results/AT8/AT8_3_LOCALIZATION_store.json`, `results/AT8/AT8_4_store.json`.
- Не менять правила/зоны/пороги — только три блокера (иначе это новая машина и новая приёмка).
- Не перезаписывать `docs/paper.md`, `docs/ref-exp.md` (это правки архитектора).
- Числа в отчёт — только из артефактов/логов, с путём.
