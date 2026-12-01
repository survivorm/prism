# AT8_5/AT8_5b — само-аудит правок РБ1–РБ3 (ДО прогона)

Аудируемые правки: `experiments/at8/AT8_5.py`, `experiments/at8/AT8_5b.py`,
`experiments/at8/validate_at8_5_machine.py`, `experiments/at8/validate_at8_5b_machine.py`,
`docs/TZ_AT8_5.md` §10, `docs/TZ_AT8_5b.md` §10.
Sha редактируемых файлов на момент аудита (до прогона, `/tmp/at8_5_r23_inputs.sha`):

```
16e19b4ba856d3741903ddd37c6ed2ca53bb2a42bde4c56468cbc9e5de1cf262  experiments/at8/AT8_5.py
a23c50fea0617b447f9ed101366878d61fe6ac3c658ae5ab2f4b4c38827ecbfd  experiments/at8/AT8_5b.py
4390078bc560f68562d95e02954a3d187e5110bb3401f1f9d583af6aacd011b4  experiments/at8/validate_at8_5_machine.py
a37f131e619448632f2b03ee70d2389d982c8fcdc36d0d23473b0c235c96f9b7  experiments/at8/validate_at8_5b_machine.py
180f8e5531969e3420031ed2602b96064a3168b3f4be1d5696735c1ed7f5a48c  docs/TZ_AT8_5.md
bb38186781fcb43ba31ddeab7fd5f5be57f1a6ef2aa653179df1f60dc2e12c7c  docs/TZ_AT8_5b.md
```

## П.1 Одинаковая статистика на обеих сторонах сравнения

Не трогал: ни одна статистическая функция, зона, порог, α, `N_PERM`, `SEED`, `MIN_CONS`,
`MIN_DOSES`, `ZONES` не изменены — `git diff` по обеим машинам содержит только: `SUBREV`,
`doc_geometry` (ветвление ошибки), 3 строки аргумента `write_instrument_defect`, 2 строки RC,
1 строку условия в `finally`, комментарии. Проверено исполнением (полный «остаток» диффа
после исключения комментариев — строки докстринга/лога/guard'а/RC, ни одной формулы, зоны,
порога или статистики):

````
$ git diff -U0 experiments/at8/AT8_5.py experiments/at8/AT8_5b.py \
    | grep -E "^[+-][^+-]" | grep -vE "^[+-][[:space:]]*#"
-    """Per-doc геометрия (B1) + проверка D_i = T_i − cut_i − 1."""
+    """Per-doc геометрия (B1) + проверка D_i = T_i − cut_i − 1 (гейт S2).
+    """
+            continue
-        logline(f"доков {len(geo)}, d_com={d_com}, "
-                f"D<127: {[k for k, g in geo.items() if g['D'] < 127]}")
+        if d_com is None:      # ни одного дока с корректной геометрией
+        logline(f"доков {len(geo)}, d_com={d_com}, "
+                f"D<127: {[k for k, g in geo.items() if g['D'] < 127]}"
-        return 0
-        return 0
```
Следствие, которое обязана подтвердить приёмка прогона: все числа claim'ов r2.3/r4 обязаны
совпасть с r2.2/r3 (кроме 7 разрешённых полей) — иначе правка затронула счёт, и это STOP.

## П.2 Ветки и guard'ы — исполнены, не прочитаны

| новая/изменённая ветка | как исполнена | факт |
|---|---|---|
| `except BuildError → write_instrument_defect(..., got)` (AT8_5.py:589-594) | `validate_at8_5_machine.py::defect_builderror` (tmp-копия стора, срез 40 значений `chat_0/series/n2/loop/ce`) | `PASS instrument_defect_builderror: rc=1 claim=yes verdict=INSTRUMENT_DEFECT gates=['gate_fail'] reason=S2: n2: рядов 15/15/15 != доков 16` |
| `doc_geometry(..., problems)` → отбрасывание дока (AT8_5.py:222-227, 562-563) | `defect_geometry` (`chat_0.D := 999`) | `PASS instrument_defect_geometry: rc=1 verdict=INSTRUMENT_DEFECT reason=S2: chat_0: D=999 != T-cut-1=127` |
| `problems is None → ValueError` (обратная совместимость) | тот же тест, вызов `M.doc_geometry({...})` без `problems` | `strict(без problems)=ValueError: S2: x: D=999 != T-cut-1=4` |
| `if d_com is None: return write_instrument_defect` (AT8_5.py:564-567) | `defect_geometry_all` (мини-стор, у обоих доков `D=999`) | `PASS instrument_defect_geometry_all: rc=1 verdict=INSTRUMENT_DEFECT reason=S2: a: D=999 …; S2: b: D=999 …` |
| `write_instrument_defect(str(exc), sha)` без `S2: S2:` (AT8_5b.py:486-490) | `validate_at8_5b_machine.py::defect_builderror` (срез `chat_0|primary|ctrl|0`) | `PASS … reason='S2: n2: рядов != доков 32'` (assert `\"S2: S2:\" not in reason`) |
| `load_pool` геометрия → probs (5b, поведение зафиксировано) | `defect_geometry` (`config.pool[chat_0].D := 999`) | `PASS instrument_defect_geometry: rc=1 verdict=INSTRUMENT_DEFECT reason='S2: chat_0: D != T-cut-1'` |
| `if status == \"crash\"` (вместо `!= \"ok\"`) | все четыре tmp-прогона main() | строка `CRASH: status=crash` из вывода исчезла, `AT8_5_DONE`/`AT8_5B_DONE` на месте |

Мёртвым новый guard не остался: каждый сценарий дал ровно ожидаемый claim (строки выше).

## П.3 Каскад (все потребители изменённых сигнатур/имён)

* `doc_geometry` — `grep -rn "doc_geometry" --include=*.py .`:
  `experiments/at8/AT8_5.py:210` (определение), `:563` (main, новый вызов с `problems`),
  `experiments/at8/AT8_5_audit.py:461` (`A5.doc_geometry(store)` — **один** аргумент,
  его правит параллельный воркер), `experiments/at8/validate_at8_5_machine.py:246`
  (тест строгого режима). Поэтому новый параметр — `problems=None` с сохранением прежнего
  поведения при `None`; единственного аргумента соседу хватает, контракт не сломан
  (исполнено: `ValueError: S2: x: D=999 != T-cut-1=4`).
* `write_instrument_defect` — все 5 вызовов (`AT8_5.py:557,567,594`, `AT8_5b.py:461,490`)
  передают переменные, определённые в области видимости вызова (`got`, `problems`, `exc`,
  `sha`); `grep -n "got_sha"` оставляет только параметр функции
  (`AT8_5.py:525,531,540`, `AT8_5b.py:446,452,461`) и строку комментария.
  Статическое доказательство: `python3 -m pyflakes` на версии HEAD давал
  `AT8_5.py:569:58: undefined name 'got_sha'`; на текущей версии этого предупреждения нет.
* Возвращаемое значение `doc_geometry` — прежний кортеж `(geo, d_com)`; добавочное
  состояние `d_com is None` обработано в единственном месте вызова внутри `main`
  (`AT8_5.py:564`) **до** любого потребления `d_com` (`build`, `compute`, `lodo`, `claim`) —
  None в арифметику/сравнение не попадает.
* `status` в обеих `main`: инициализация `\"crash\"`, значения `\"ok\"` на 4 (AT8_5) / 2 (5b)
  путях записи claim; единственный потребитель — `finish_trackio(tr, status)` и условие
  лога. Ни `None`, ни неинициализированного пути нет (`try/finally` без раннего `return`
  до инициализации).

## П.4 json-санитайз

* Все claim/manifest калибр-артефакты пишутся `tools/artifact_io.dump_json_atomic`
  (`allow_nan=False`) — код не менялся; tmp-прогоны `main()` записали 4 claim'а без
  исключения (`claim=yes` в строках тестов), т.е. санитайз пройден исполнением.
* Новые поля калибровки `defect_cases` несут только `str | int | None | bool`
  (`name, expect, got, ok, rc, reason, error, strict`) — numpy-объектов нет; запись
  прошла `allow_nan=False` (`calibration → results/AT8/AT8_5_machine_calibration.json`).
* Тестовые записи в tmp (`json.dump` стора и `claim_r3.json`) — обычные str/int/float из
  исходного стора, NaN не создаётся (стор читается и пишется теми же значениями).

## П.5 Долгие прогоны

Прогоны шага 3 — `setsid nohup ./run_one.sh <имя> "python3 …" &` (не инлайн-цитата,
flock-лок по имени, лог в `/tmp/<имя>.log`, `RUN_RC` дописывается). Перед лончем —
`MemAvailable` (17G ≥ гейта 10G) и `pgrep` на отсутствие живого прогона той же машины.

## П.6 Калибровки/контроли читаются первыми

* Приёмка per-revision сформулирована **до** данных и записана в §10 обоих ТЗ: вердикт +
  набор разрешённых расхождений. Это же здесь: расхождение любого поля вне списка = STOP.
* Нулевой контроль по построению: правила не менялись ⇒ ожидаемое число расхождений = 0
  (кроме 7 разрешённых). Позитивный контроль машины (`s_pos`) публикуется в claim и обязан
  остаться `PASS`.
* Калибровки валидатора: раздел `cases` (профили вердиктов) побайтово совпал с версией HEAD,
  добавлен только ключ `defect_cases` — т.е. ветки правил не сдвинулись:

```
results/AT8/AT8_5_machine_calibration.json   cases equal: True | coverage equal: True | 3of4 equal: True | new keys: ['defect_cases']
results/AT8/AT8_5b_machine_calibration.json  cases equal: True | coverage equal: True | 3of4 equal: True | new keys: ['defect_cases']
```

## П.7 Числа артефакта vs код

Все sha, цитируемые в отчёте, берутся из `sha256sum`/полей claim'а после прогона; правки
после старта прогона шага 3 не планируются (ТЗ и коды заморожены до лонча — sha в шапке
этого файла). Если правка всё же понадобится — она фиксируется как «ветка не взята» и
требует перепуска.

## П.8 Ревью как файл

`docs/dynamic/AT8_5_AT8_5B_REVIEW_R2.md`: sha256
`fc2155c396375abffb04ddf32ec2533390af6c7513bbc464d27f4b35a1926dc3`, `VERDICT: REVISE`
(строка 29), маркер `REVIEW_AT8_5_5B_R2_DONE` в конце. Правки соответствуют РБ1/РБ2/РБ3
этого файла, а не пересказу из чата.

## П.9 Мелочи в новом коде

* Новых мёртвых параметров/констант нет: `problems` используется в обеих ветках,
  `_PATCHED` — в `_main_on_store`, `DEFECT_CASES` — и в цикле проверок, и в счётчике
  `all {len(CASES)+3+len(DEFECT_CASES)}` (магическое число в строке итога заменено счётчиком).
* `python3 -m pyflakes` по четырём файлам: новых предупреждений нет; остались два
  **унаследованных** — `AT8_5.py:450 local variable 'up' is assigned to but never used`
  (в `decide.pred_branch`, вердиктный код, не трогаю) и `AT8_5b.py:412 local variable
  'rng' is assigned to but never used` (в `corners`, диагностика). Оба присутствуют и на
  HEAD (`/tmp/at8_head/AT8_5.py:435`, `/tmp/at8_head/AT8_5b.py:412`) — вне трёх блокеров.
* Предупреждение HEAD `validate_at8_5_machine.py:15: 'json' imported but unused` снято —
  `json` теперь используется тестами.

## П.10 Машина и вердикт

* Сторы не перепускаются: `results/AT8/AT8_3_LOCALIZATION_store.json`
  (`0c9e73099d74d927…`, md5 `ea5e8fe0e8c382243483215eebf4f840`) и
  `results/AT8/AT8_4_store.json` (`1278d40bab386e84…`, md5 `0d673096826b28242df4f7d099d9a8f6`)
  открываются только на чтение; sha сверяются после всех прогонов.
* Машина версионируется: `MACHINE` не изменён (`at8_5-r2`, `at8_5b-r1` — поле `machine`
  обязано совпасть при приёмке), `machine_subrevision` → `r2.3` / `r4`.
* Старые вердикты не уничтожаются: копируются в `/tmp/at8_5_prev.json`,
  `/tmp/at8_5b_prev.json` до прогона (sha `16763267cf665347…`, `72bd087fc0329f68…`) и
  остаются в git (ревизии r2/r2.2 и r1/r2/r3 в истории); все опубликованные вердикты
  по-прежнему перечислены в §10 ТЗ.
* Правило решения не меняется задним числом: правило приёмки записано в §10 до прогона;
  claim самообъясняющий — поля `machine_subrevision/tz_sha256/script_sha256/gates` не
  удалены, добавлен только RC (вне claim'а).
* Числа провенанса — факт из источника: `tz_sha256`/`script_sha256` пишет сам прогон через
  `sha256_file`, `store_sha256` — `sha256_file(STORE)`; приёмка сверяет их с `sha256sum`, а
  не с прозой ТЗ.

## П.11 Комментарий с причиной — только с замером

Новые комментарии содержат либо факт из кода, либо ссылку на замер:
`AT8_5.py:591-592` («был NameError: got_sha» — подтверждено pyflakes по HEAD и строкой
теста), `AT8_5b.py:488` (двойной префикс — подтверждено строкой теста `reason='S2: n2: …'`),
`AT8_5.py:212-219` (доклад о контракте `problems`, подтверждено двумя тестами).
Ни одного объяснения «почему так получилось» без замера не добавлено; причина расхождения
`tz_sha256` в §10 формулируется как «ТЗ правился после прогона» — это воспроизведённый
ревью r2 факт (переписана вся история файлов, записанных sha нет).

## Что останется проверить ПОСЛЕ прогона (приёмка шага 3)

1. `claim.tz_sha256 == sha256sum docs/TZ_AT8_5.md` (`180f8e55…`) и
   `docs/TZ_AT8_5b.md` (`bb381867…`).
2. `claim.script_sha256 == sha256sum experiments/at8/AT8_5*.py` (значения в шапке).
3. Сравнение с `/tmp/at8_5_prev.json`, `/tmp/at8_5b_prev.json`: расхождения только в
   `wall_s, started_at, finished_at, tz_sha256, machine_subrevision, script_sha256,
   store_sha256` (последние два/три могут и не измениться — `store_sha256` не должен).
4. Вердикты: `CE_INCONSISTENT_ACROSS_DOSES` (AT8_5), `CE_LOCALIZED_FINITE · UNDETERMINED`
   (AT8_5b), `gates.s3 = "14/16"` (AT8_5b), RC=0 у обоих прогонов.

## Факт приёмки (записано ПОСЛЕ прогона; полные числа — `AT8_5_R2B_EXEC_REPORT.md`)

1. `tz_sha256` AT8_5 = `180f8e5531969e34…` = sha256 `docs/TZ_AT8_5.md` ✓ (в прогоне r2.3);
   `tz_sha256` AT8_5b = `bb38186781fcb43b…` = sha256 `docs/TZ_AT8_5b.md` ✓.
2. `script_sha256` обоих claim'ов = sha256 текущих `experiments/at8/AT8_5*.py` (значения в
   шапке этого файла) ✓; `store_sha256` не изменился и равен sha стор на диске ✓.
3. Расхождения верхнеуровневых полей против `/tmp/at8_5*_prev.json` — ровно
   `machine_subrevision, script_sha256, started_at, tz_sha256, wall_s`; список
   `UNEXPECTED diffs` пуст у обеих машин (`finished_at` в claim'ах нет — он только в
   манифестах; `store_sha256` не изменился). STOP не сработал.
4. Вердикты: AT8_5 `CE_INCONSISTENT_ACROSS_DOSES` (`OPEN (долг: доза-нарушитель, ≤30 мин)`),
   AT8_5b `CE_LOCALIZED_FINITE · UNDETERMINED`, `gates.s3 = "14/16"`; `RUN_RC=0` у обоих
   прогонов (`/tmp/at8_5_r23.log`, `/tmp/at8_5b_r4.log`), маркеры `AT8_5_DONE`/`AT8_5B_DONE`
   в `logs/AT8/AT8_5_run.log`, `logs/AT8/AT8_5b_run.log`.
5. Сторы после всех прогонов: AT8_3 `0c9e73099d74d927…`, AT8_4 `1278d40bab386e84…` — совпали
   с записанными до начала работ; `tools/gate_all.sh` → rc=0 (`G1: test_named=7 collected=21
   dead=0 allowlist_unused=0`).
