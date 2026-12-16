STATUS: GREEN — RUN_RC=0 + ALPHA_SEMANTICS_REPORT_DONE; gates_hard и layers идентичны /tmp/report_before.json; единственный фикс сессии — experiments/e16/e16s_alpha_semantics_report.py:253 (`labels |= ll` → `labels.update(ll)`, UnboundLocalError в замыкании).
## 1. Шаги (по порядку, как в задаче)
1. `cat docs/dynamic/PROMPT_ALPHA_REPORT_FINISH_R1.md` — файл непустой, совпадает с постановкой S_A.
2. `py_compile` — OK, без правок.
3. `--selftest` (до моего фикса) — RC=0, все самотесты OK (print/mutation/classify/resolve).
4. Запуск №1 через `./run_one.sh sb8_alpha_report …` — RUN_RC=1, новый краш (см. §2).
5. Фикс строки 253, повтор `py_compile` + `--selftest` — RC=0.
6. Запуск №2 через `./run_one.sh` (BUSY не было ни разу) — RUN_RC=0, маркер `ALPHA_SEMANTICS_REPORT_DONE`,
   лог `/tmp/sb8_alpha_report.log`.
7. Сравнение `results/E16s/sb8_alpha_report.json` с `/tmp/report_before.json` — см. §3.

## 2. Что чинил
- **Файл:** `experiments/e16/e16s_alpha_semantics_report.py:253` (в хелпере `add()` внутри `scan_docs`).
- **Причина:** `labels |= ll` внутри вложенной функции — аугментация создаёт ЛОКАЛЬную привязку `labels`
  в `add()`, внешний `labels` замыкания не читается → `UnboundLocalError: cannot access local variable
  'labels'` на первой же итерации разбора документов. (Краш из постановки, `ValueError: not enough values
  to unpack`, был уже закрыт в рабочем дереве до сессии хелпером `add()` с guard'ом ДО распаковки;
  guard жив: `resolve(..., want_labels=True)` возвращает `[]` для не-ссылки и `(out, labels)` для ссылки,
  `if not got: return` ловит именно путь `[]`.)
- **Фикс:** `labels |= ll` → `labels.update(ll)` (in-place метод не создаёт привязку). Плюс комментарий
  с причиной на той же строке.
- **Как проверил:** (а) `py_compile` OK; (б) `--selftest` RC=0; (в) полный прогон через `run_one.sh`
  дошёл до `ALPHA_SEMANTICS_REPORT_DONE` с RUN_RC=0 — прежнее место краша (`add(re.sub(...))` в цикле
  по `refs`, строка 261) выполнено на реальных 244 строках трёх документов без исключения.

### Отклонения от формулировок постановки (зафиксированы, ничего не тронуто)
- Маркер само-теста: постановка ждёт `SELFTEST_OK`, скрипт печатает `SELFTEST_ONLY_OK`
  (committed-поведение HEAD, строка 447, смысл «запущен только само-тест»). Само-тест функционально
  зелёный (RC=0, все проверки). Строку не менял — это committed-контракт вывода, не предмет починки.
- Флажок `--docs-gate warn` не читается скриптом (обработывается только `--selftest`) — инертный
  passthrough, на поведение не влияет.
## 3. Сравнение с /tmp/report_before.json (по полям)
- **gates_hard** (жёсткие гейты A..F): ИДЕНТИЧНЫ (`failed=[]`, `n_checks=22`).
- **layers** (опубликованные пороги + пересчёты + halves + kривые мощности): ИДЕНТИЧНЫ.
- **provenance** (script_sha прод-скрипта, disk==artifact, commit): ИДЕНТИЧНЫ.
- **doc_cross.n_numeric_lines**: 244 = 244, идентично.
- **doc_cross.n_uncited**: 237 → 232 — изм. допустимо (docs_check). Причина: улучшенное разрешение
  ссылок в рабочем дереве (`*` на любом уровне пути, labels) теперь разрешает 5 строк, которые раньше
  были «без ссылки».
- **doc_cross.flags**: было 11 записей класса COARSE (4× ASK_OUTSIDE…:90 лит 0.3, 3× ALPHA_SEMANTICS…:10,
  4× TZ…:108) → стало 2 записи класса COARSE_WILDCARD (см. §4). Допустимо (docs_check). Причина: новый
  `classify()` с правилом GRID_LABEL (литерал-метка сетки «0.3» = точка alpha-сетки, не значение)
  и константами REL_INFO/REL_MATCH из рабочего дерева.
- **meta.git_commit**: b1c182dc → f4899754 (HEAD на момент старта прогона; HEAD сдвинулся в 16:17:58
  коммитом методологии, не касающимся скрипта) — допустимо (meta.*).
- **meta.script_sha**: 19839411… → 73e8686e… = фактический sha256 скрипта на диске после фикса —
  допустимо (meta.*), сверено: `sha256sum` файла == поле артефакта.
- Примечание: постановка называет поля `gates` / `reproduced.published` / `reproduced.gate_values` —
  таких ключей в схеме артефакта НЕТ (проверено: keys = doc_cross, gates_hard, layers, meta, provenance).
  Фактические эквиваленты (`gates_hard` + `layers`) сравнены и идентичны — STOP-условие не сработало.
## 4. Финальный docs_check (из results/E16s/sb8_alpha_report.json:doc_cross)
- строк с числами (n_numeric_lines) = **244**; без разрешимой ссылки (n_uncited) = **232**;
  **покрываемость = 1 − 232/244 = 0.05** (печатано в логе: «покрываемость 0.05»).
- Классы флагов: **MISMATCH = 0, COARSE = 0, COARSE_WILDCARD = 2**:
  1. `docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_DISPOSITION_R1.md:115` — литерал **0.51** против
     артефактных {0.3997, 0.4612, 0.49, 0.5138, 0.6228} (ссылка на несколько слоёв/точек сетки —
     информационный класс, не сигнал «другое число»).
  2. `docs/TZ_E16S_SB8_ABSBENCH.md:122` — литерал **0.049** против артефакта {0.0493} (та же
     COARSE_WILDCARD-семантика: запись в 3 знака одного из значений широкой ссылки).
- Жёсткие проверки (gates_hard): **0 падений из 22**; gates прод-скрипта failed=[];
  провенанс: disk==artifact=True, sha восстановлен из commit bdecb32c7617.

## NOTES
- STOP-условий не сработало: ожидаемые числа не менял, gates_hard/layers не разошлись, BUSY не было.
- git add / git commit не делал (запрещено задачей); фикс живёт в рабочем дереве, `meta.script_sha`
  артефакта соответствует рабочему дереву ПОСЛЕ фикса (т.е. артефакт воспроизводится из текущего
  файла, а не из HEAD — если фикс не закоммитят, G7-гейт на артефакт будет красный).
- Чужие файлы (PROMPT_MESHNUM_REVIEW.md, kernel.ipynb и др. из `git status`) не трогал.
EXEC_REPORT_DONE

## Шаги (по порядку ТЗ S_A)
1. `py_compile experiments/e16/e16s_alpha_semantics_report.py` — COMPILE_OK (без правок).
2. `--selftest` — сначала RC=0, но маркер был `SELFTEST_ONLY_OK`, а ТЗ требует `SELFTEST_OK`
   → одна правка (см. ниже) → перепуск: все 4 самотеста OK + `SELFTEST_OK`, RC=0.
3. Запуск `./run_one.sh sb8_alpha_report … --docs-gate warn` (setsid nohup, ps-проверка
   перед запуском: копий нет, BUSY не было). Итог в /tmp/sb8_alpha_report.log:
   `RUN_RC=0`, маркер `ALPHA_SEMANTICS_REPORT_DONE`, 0 FAIL-строк.
4. Сравнение `results/E16s/sb8_alpha_report.json` с `/tmp/report_before.json` — ниже.
5. Этот файл.
6. Иероглифы не проверял, git add/commit не делал, чужие файлы не трогал.

## Что чинил
### Правка этой сессии (1 строка)
- `experiments/e16/e16s_alpha_semantics_report.py:447` — `print("SELFTEST_ONLY_OK")` →
  `print("SELFTEST_OK")`. Причина: шаг 2 ТЗ S_A требует маркер `SELFTEST_OK`; репо-конвенция
  (`experiments/_audit_checks/s11_v3_probe_r5.py:1216`, `experiments/sycl/exp94_s5_dryrecon.py:456`)
  — именно `SELFTEST_OK`. Ослабление проверок: НЕТ — самотесты не тронуты, изменён только
  печатаемый маркер. Проверка: перепуск `--selftest` напечатал `SELFTEST_OK`, RC=0;
  `grep SELFTEST_ONLY_OK` по репо — ноль ссылок на старый маркер.
### Уже было внесено в рабочий файл ДО моей сессии (git diff vs HEAD f4899754…, не закоммичено)
- `scan_docs`: хелпер `add()` (~строка 242) проверяет пустое разрешение ДО распаковки
  (`resolve(..., want_labels=True)` на early-return-путях возвращает список `[]`,
  не кортеж) — это и есть фикс `ValueError: not enough values to unpack (expected 2, got 0)`.
  Проверил exec'ом точного фрагмента: 3 не-ссылки (`gates.values`, `layers.99.null_sd`,
  `totally_bogus`) дают `[]`, guard срабатывает до unpack; контрольный фрагмент БЕЗ guard
  падает ровно тем же ValueError — баг и фикс подтверждены.
- Классификатор `classify()` (GRID_LABEL/COARSE/OK/MISMATCH), константы
  REL_MATCH=0.05 / REL_INFO=0.005 / HALF_ULP=0.5, wildcard-разрешение `*` на любом уровне
  пути, `selftest_classify` с тремя мутационными дозами (REL_INFO=0.9, HALF_ULP=0.0,
  REL_MATCH=0.5 — все три ломают эталон, после отката классификация возвращается).
  Пороги классов я НЕ менял — мутационный кейс под правку порогов не потребовался.

## Сравнение с /tmp/report_before.json (по полям)
Примечание: поля ТЗ «gates (A..F) / reproduced.published / reproduced.gate_values» в
артефакте реально называются `gates_hard` / `layers` (published + recomputed) / значения
гейтов прод-скрипта печатаются в stdout из неизменённого исходного артефакта.
Сопоставление: gates(A..F)→gates_hard, published→layers.

| Поле | before → now | Вердикт |
|---|---|---|
| gates_hard (жёсткие A..F) | `failed=[], n_checks=22` → то же | ИДЕНТИЧНО ✓ |
| layers (published + recomputed, все 5 слоёв) | глубокое сравнение | ИДЕНТИЧНО ✓ |
| provenance (sha скрипта прод-артефакта, disk==artifact, commit bdecb32c…) | → то же | ИДЕНТИЧНО ✓ |
| doc_cross (docs_check) | n_numeric=244 (без изм.); n_uncited 237→232; флаги 11×COARSE → 2×COARSE_WILDCARD | ИЗМЕНИЛОСЬ — разрешённое поле |
| meta.script_sha | 19839411… → a5958e95… | ИЗМЕНИЛОСЬ — разрешено (рабочая версия скрипта другая + моя 1-строчная правка) |
| meta.git_commit | b1c182dc… → 7b0f6b27… | ИЗМЕНИЛОСЬ — разрешено (HEAD репо сместился между прогонами) |

Вход не тронут: sha256 `results/E16s/sb8_alpha_semantics.json` = 041f5092… в обоих
мета-блоках — отчёт является чистой функцией того же входа.

Почему doc_cross легитимно изменился: before-артефакт (15:46) сгенерирован
предыдущей версией скрипта (sha 19839411…) без правила GRID_LABEL и без wildcard-меток
сетки alpha: литералы `0.3`/`0.4`/`0.5` на строках 90 (ASK_OUTSIDE…), 10 (ALPHA_SEMANTICS…)
и 108 (TZ_E16S…) были метками точек сетки alpha (0.05/0.10/0.15/0.3/0.4/0.5…), а не
заявленными значениями — 11 ложных COARSE сняты; строки 115 (ASK_OUTSIDE…) и 122 (TZ_E16S…)
переклассифицированы в COARSE_WILDCARD как широкие ссылки `layers.*.…`. Это улучшение
сверщика (WARN-класс), а не изменение данных.

## Финальный docs_check
- Покрываемость: 244 строки с числами, 232 без разрешимой ссылки → 0.05
  (12 строк с разрешимой ссылкой на артефакт).
- MISMATCH: 0.
- COARSE: 0.
- COARSE_WILDCARD: 2
  - `docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_DISPOSITION_R1.md:115` — литерал `0.51`
    против значений [0.3997, 0.4612, 0.49, 0.5138, 0.6228] (близко к 0.5138).
  - `docs/TZ_E16S_SB8_ABSBENCH.md:122` — литерал `0.049` против [0.0493].
- Артефакт прогона: `results/E16s/sb8_alpha_report.json`,
  sha256 = 678f6b56d2312c7538e9a6590950d970ecaa18f7d3044cef0b1520af619683c8.

## NOTES / остаточные риски
- Рабочая версия скрипта (123 строки добавлений) НЕ закоммичена — ТЗ запрещает git add/commit;
  артефакт в results/E16s/ соответствует именно этой рабочей версии (meta.script_sha
  a5958e95… = sha файла на диске, disk==artifact:True для прод-скрипта).
- `--docs-gate warn` в команде запуска скриптом не парсится (argv читается только на
  `--selftest`) — аргумент инертен, на поведение не влияет.
- STOP-условий не сработало: ожидаемые числа не менял, gates/published не разошлись,
  BUSY не было.

EXEC_REPORT_DONE
