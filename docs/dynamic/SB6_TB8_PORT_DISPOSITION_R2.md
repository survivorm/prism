# DISPOSITION — SB6_TB8_PORT_REVIEW_R2 (VERDICT: NO-GO)

Предмет ревью: HEAD=4ce97f0, `experiments/e16/sb6_tb8_alloc_k.py` + `tools/kaggle_tb8.sh`.
Все четыре пункта закрыты ДО пуша. Номер пункта → что сделано → чем замерено.

## 1. MAJOR «sha восстановим ничем, P2 глушит P4» — ЗАКРЫТО
- `meta.script_sha` теперь sha **гитового** файла, `meta.kernel_runtime_sha` — sha залитых
  байтов; связь — обратимое де-инжектание (`_shas()`), рецепт в артефакте (`provenance_recipe`).
- В `meta` уезжает **весь** `K_BUILD_STAMP` (`build_stamp.{commit,local_sha,built_at}`) —
  `built_at` больше не потерян, залитые байты воспроизводимы со знанием рецепта.
- `BUILD_MANIFEST` пишется в `logs/E16s/sb6_tb8_build_manifest_r3.txt` (git), а не только в /tmp.
- P4 больше не «выключается» красным P2: формы дампов прогоняются через НАСТОЯЩИЙ
  `gate_provenance` тестом E7 (`tests/test_tb8_crash_dump.py`); фактическая строка запуска:
  `[E7] gate_provenance по 3 формам: checked=31 наших-фейлов=0 data_sha_checked=3 OK=True`.
- Замер (тест `test_inject_then_deinject_is_identity`): залитые байты → де-инжект → sha
  **совпадает с гитовым blob** (`git_sha == git_blob`).

## 2. MAJOR «зелёная sha принадлежит не тому файлу» — ЗАКРЫТО
Обе ветки в одном дампе: `script_sha`/`script`/`git_commit` (git-ревизия kernel'а) и
`local_source.{script,script_sha}` (r2/CPU-скрипт,sha из метки сборки). Различие имён
зафиксировано текстом в `provenance_recipe` + в шапке `_shas()`, чтобы следующее ревью
не спорило о каноническом имени.

## 3. MAJOR glob — ЗАКРЫТО по трём подпунктам
- (а) все кандидаты сохраняются в `_STORE_CANDIDATES` и уезжают в `meta.store_candidates`;
  в лог старта печатается `cands=`.
- (б) `resolve_store()` вызывается **из `main()` под существующим try** (строка 326),
  `STORE` на уровне модуля = `""`; отказ монтирования теперь даёт `_crash.json` с
  провенансом (тест `test_store_not_resolved_at_import`).
- (в) listing — два уровня (`/kaggle/input/*` + `/*/*`, кап 40), в сообщение ошибки
  печатается список кандидатов.

## 4. MINOR «запасные ветки» — ЗАКРЫТО
- Резервная ветка `git rev-parse HEAD` удалена вместе с `_git()` и мёртвым
  `GIT_COMMIT_MAIN` (пункт 9 само-аудита: мёртвый двойник вычищен в том же коммите).
- Пустые `COMMIT`/`LOCAL_SHA` фейлятся на сборке (`BUILD_BLOCKED`), а не через 8 часов.
- `STORE`-else с невалидным абсолютным путём удалён.

## Сверх замечаний (найдено при проверке обратимости — две настоящие поломки)
1. **Инжект съедал собственные маркеры.** Пока маркеры встречались в файле >1 раза
   (`_shas()` и `PROV_RECIPE`), `str.replace` обвязки заменял и их — де-инжект становился
   пустой операцией, `script_sha` = мусор, артефакт выглядел «заполненным» (замер 12:36).
   Мера: маркеры собираются функцией `_markers()` из частей, литерал встречается ровно
   один раз; обвязка(assert `count == 1`) + тест `test_markers_unique_in_git_file`.
   Всего в `tests/test_tb8_crash_dump.py` 6 pytest-тестов (замер: `6 passed in 51.19s`).
2. **`_markers()` собирала неверные имена:** `"@"+k+"@"` → `@COMMIT@` (12:44), а для
   `built_at` — `@@BUILT_AT@@` вместо `@@BUILT@@` (12:46). Оба давали молча невосстановимый
   sha. Мера: теги заданы словами; тест `test_markers_match_wrapper_script` сверяет
   их с `tools/kaggle_tb8.sh`.
3. Обвязка теперь делает **независимое** подтверждение после харвеста: `kaggle kernels pull`
   (замер 12:50: API отдаёт залитый исходник байт-в-байт) → sha == `kernel_runtime_sha` →
   де-инжект == `script_sha`. Вера заменена сверкой.
4. Удалён некоммутируемый crash-дамп `exp128_sb6_tb8_alloc_r3k_crash.json` (wall 0.3 с,
   `D={}`, `partial={"status":"starting"}`, sha убитой ревизии, в git не попадал) — он давал
   единственный P2 по линии TB8 и не является опубликованным результатом.

## Итог
Помехи измерительной части нет (правка коснулась только провенанса и пути стора).
Пуск пула: `./tools/kaggle_tb8.sh push`.

TB8_PORT_DISPOSITION_DONE
