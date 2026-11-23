# Ревью кода гейтов G1/G2/G6 (итерация 1)

sha256 файлов:

```
$ sha256sum tools/gate_*.py tools/artifact_io.py tools/gate_all.sh tools/test_gates.py tools/gate_allowlist.txt
13331e8c6075d2db4bef8875fde14d40b659136cfd4d53c2995c84cbecdf313b  tools/gate_artifacts.py
6d6ba093068cafbcedb9dc0e90b4c56b0c32f138dd653893b849a858ab6edc95  tools/gate_collect.py
c743a332e960193c444f9782b8182fc0620bd13b31b10a3ada96200affbdfde2  tools/gate_paths.py
a0eceb6864d310905ae54405bf266e5324a775def5664c57e63d221f2cba77b9  tools/artifact_io.py
634b8aab19b3a74774bad7ec3d9105d0267aa815b5cb4f22027f5c056072ee84  tools/gate_all.sh
bd22b6675876ed6ccf229919cb40ae1269a41217f7ed0b81e579d97571eeba97  tools/test_gates.py
b91895321a7568eed50a2f7790a14e551954037b127c20df3bc444dd3e124920  tools/gate_allowlist.txt
```

дата: 2026-11-20T18:24:27+03:00 (HEAD `cba89fc`), ревьюер: qwen-next (headless), модель: идентификатор
рантайм не сообщил (сессия `qwen-next`, уровень full). Объект — **код** гейтов, не ТЗ. Все команды прогнаны в этом дереве; ничего кроме этого файла не изменено
(`git status --porcelain` до начала ревью показывал только уже изменённые docs/— чужая работа).

## A. Гейты падают? **Да** — подтверждено и тестами, и двумя ручными негативными сценариями.

**A.1. Батарея.**

```
$ timeout 180 .venv/bin/python -m pytest tools/test_gates.py -q -p no:cacheprovider
7 passed in 7.34s            (RC=0; -v: 7 PASSED, 0 FAILED)
```

Что доказывает каждый (по `-v`-списку и чтению тела теста, `tools/test_gates.py`):

| # | тест | что реально доказывает | сила |
|---|---|---|---|
| 1 | `test_g1_fails_on_collection_error_and_empty_test_file` | G1 называет `DEAD_TEST` и RC=2 (битый импорт), и RC=5 (`def main()` без тестов); рабочий файл не тронут; после внесения обоих в allowlist — RC=0 | сильная: обе ветки падения + ветка снятия |
| 2 | `test_g2_number_of_dirname_is_counted_exactly` | глубина фиксирована, варьируется **число** `dirname`; 1 и 3 dirname дают **разные** цели (`len(seen_targets)==2`) — регрессия на «считаем глубину файла, а не dirname»; кейс с 2 dirname при заранее созданном каталоге даёт `refs==[]` | сильная; но см. замечание N-3: все три кейса дают `file_missing`, т.е. тест **не** проверяет класс, валящий RC |
| 3 | `test_g2_dir_missing_blocks_and_allowlist_releases` | `DIR_MISSING` → RC=1; `links=1` → RC=0; `links=7` → RC=1 (`ALLOWLIST_STALE`) | сильная: это и есть enforcement `links=K` |
| 4 | `test_g2_alias_form_is_visible` | алиас `_ROOT = dirname(dirname(abspath(__file__)))` виден, цель `alias_root/a/results/x.json` | сильная: регрессия на слепоту r1 и на баг `dirname("\x00FILE")==""` |
| 5 | `test_g6_three_reasons_and_gz` | INVALID + NONFINITE (в т.ч. внутри `.gz`) + NROWS → RC=1; после allowlist трёх файлов RC **всё равно 1** (NROWS нелегализуем) | сильная: три причины + gzip + «allowlist не всесилен» |
| 6 | `test_g6_store_excluded_from_canon` | `results/AT0/store/blob.json` вне канона, соседний `keep.json` внутри | сильная: канон §3.3 защищён тестом |
| 7 | `test_dump_json_atomic_rejects_nan_and_keeps_target_untouched` | NaN → `ValueError`, целевой файл байт-в-байт прежний, tmp-файл убран | сильная: `allow_nan=False` + `os.replace` работают как заявлено |

Дыра в покрытии (не блокер): **ни один тест не проверяет `file_missing → RC=0`** сквозняком через
`main()` (тест 2 зовёт `scan_file`, а не `main`), и **нет теста на `ALLOWLIST_UNUSED`** ни для одного
гейта — печатная ветка есть в коде, проверена только мной вручную (§C.3).

**A.2. Ручной негативный сценарий G1 (tmp, подмена REPO из python).**

```
$ T=$(mktemp -d); echo 'import definitely_no_such_module_xyz' > $T/experiments/test_bad.py; <test_ok.py рядом>
$ .venv/bin/python -c "import gate_collect as g; g.REPO='$T'; g.AREAS=('experiments',); print(g.main())"
DEAD_TEST experiments/test_bad.py  (collection error)
G1: test_named=2 collected=1 dead=1 dead_allowlisted=0 allowlist_unused=0 t=2.9s
RC= 1
```

Ожидание (RC=1, `DEAD_TEST test_bad.py`) выполнено; соседний валидный тест собран (`collected=1`) и
не помечен ⇒ гейт не валит всё подряд.

**A.3. Ручной негативный сценарий G6 (NaN в tmp).**

```
$ U=$(mktemp -d); printf '{"a": NaN}' > $U/results/x.json
$ .venv/bin/python -c "import gate_artifacts as a; a.REPO='$U'; print(a.main())"
NONFINITE results/x.json  (1 значений)
G6: canon_files=1 canon_mb=0.0 invalid=0 nonfinite_files=1 nrows_mismatch=0 allowlisted=0 t=0.0s
RC= 1
```

Тот же вход после `G6⇥results/x.json⇥причина` → `RC=0`, `allowlisted=1`, строка `NONFINITE`
печатается и при снятии (правильно: дефект виден, просто легализован).

**Вердикт A:** гейты падают на своих дефектах, падают поимённо и снимаются только allowlist'ом.
Третье падение (G2 `DIR_MISSING`) — §B/§C.

## B. RC-семантика §4 — **соответствует** (с одной неисполняемой оговоркой про бюджеты)

| требование §4 | чем проверено | вердикт |
|---|---|---|
| G1: RC=2 и RC=5 → `DEAD_TEST` | тест 1 (обе ветки) + мой tmp (`import definitely_no_such_module_xyz` → `(collection error)`) | держится |
| G1: allowlisted не валяет, отдельный счётчик | реальный прогон: `dead_allowlisted=5 … RC=0`; в логе приёмки 5 строк `DEAD_TEST … (allowlisted)` | держится |
| G2: RC=1 **только** на `dir_missing`, `file_missing` → `INFO` | `grep -c "^INFO FILE_MISSING" = 42` при `gate_all: total=44s rc=0`; и сквозной tmp-прогон `main()`: `INFO FILE_MISSING exp/sub/ok.py` + `RC= 0` | держится |
| G6: RC=1 на невалидном JSON / нефинитных / `n_rows` | tmp: `INVALID broken.json.gz (BadGzipFile)`, `NONFINITE x.json (1 значений) RC=1`, `NROWS nr.json (meta.n_rows=2 != len(rows)=1) RC=1` | держится |
| G6: `.gz` через gzip | тест 5 (NaN внутри `.gz` → NONFINITE, не INVALID) + мой битый `.gz` → `BadGzipFile`, не `JSONDecodeError` ⇒ ветка `gzip.open` реально проходит | держится |
| G6: `results/**/store/**` вне канона | `canon()` на реальном дереве: `canon_files=435 store_in_canon=0`; независимый glob: 480 всего − 45 store (425.8 МБ) = 435 | держится |
| NDJSON/архивы не в каноне | tmp: в канон попали только `broken.json.gz`,`nr.json`; `nd.jsonl` и `raw_x.json.tar.gz` — вне. В реальном дереве: `jsonl в каноне=0 tar.gz в каноне=0` | держится |
| G6 `Infinity` | tmp `{"a": Infinity}` → `NONFINITE (1 значений) RC=1` (не только NaN) | держится |
| G6: `except Exception` не проглатывает ошибку прав | tmp `chmod 000` → `INVALID results/locked.json (PermissionError)`, **RC=1**. Не проглатывает, но метка врёт (см. F-3) | держится с оговоркой |
| агрегатор rc=0 на дереве / rc=1 при падении любого гейта | `./tools/gate_all.sh` → `total=44s rc=0` (второй замер `real 0m43.376s`); эмуляция падения без правки репо — тот же код-путь через override: `PY_BIN=/bin/false ./tools/gate_all.sh` → `total=0s rc=1`; `PY_BIN=/bin/true` → `rc=0`. Значит `for gate in …; "$PY_BIN" tools/gate_${gate}.py \|\| rc=1` действительно ловит любой ненулевой RC (в т.ч. traceback с кодовым 1) | держится |

**B-1 (правка, не блокирующее): бюджеты напечатаны, но не исполняются.** В `gate_all.sh` нет ни
`timeout`, ни сравнения с 60/30/20 — только `echo total=`. Хуже того, `gate_collect.TIMEOUT_S = 120` —
на **один файл**: 7 файлов × 120 с = 840 с худшего случая против декларации «≤120 с». Docstring G1
сам себе противоречит («бюджет 60 с на гейт» при `TIMEOUT_S = 120`). Факт сегодня: 26.8 / 9.0 / 7.7 с,
вместе 44 с — в бюджет укладывается с запасом, но механизм защиты отсутствует. Чинить:
`timeout 60 "$PY_BIN" tools/gate_${gate}.py || rc=1` (плюс `|| [ $? = 124 ]` → свой текст), и
понизить per-file timeout до ~40 с.

## C. Allowlist §5 — **структура честная, enforcement работает; две дыры в парсере**

```
$ python -c "<разбор tools/gate_allowlist.txt>"
строк-записей= 80 ; без табуляции: [] ; записей без причины: 0 ; дубликаты ключей: []
по гейтам: {'G1': 5, 'G2': 69, 'G6': 6}
G2 записей= 69  sum links= 184  все G2 с links= True
```

* **Соответствие фактам.** `sum links = 184` = печать гейта `dir_missing_links=184` = `paths_sym_scan.json
  → by_kind.dir_missing = {refs: 184, files: 69}`; `allowlist_entries=69` = `dir_missing_files=69`;
  `file_missing_links=42` = скан (42 ссылки / 31 файл) и в allowlist **не входит** — как §5 и требует.
  G1 — 5 записей (at0_7_tests, e31_40/test_exp39f_math, at8/test_at8_2_{cells,resume,verdict}),
  G6 — 6 (at2e_smoke_r1 + 5 нефинитных). Всё сходится.
* **`links=K` enforcement — работает.** tmp-копия allowlist (репо не тронуто): `links=2` при 2 дефектах
  → `RC=0`; `links=1` → `ALLOWLIST_STALE a/b/p.py (links=1, фактически 2)` + `RC=1`; `links=0` → тоже STALE.
  Т.е. маска не «широкая» в обе стороны.
* **`ALLOWLIST_UNUSED` печатается** (tmp-запись `G2⇥a/gone.py⇥links=1⇥…` → `ALLOWLIST_UNUSED a/gone.py (G2)`,
  RC не трогает). Опечатка в пути записи **не** маскирует дефект: F11 — запись с несуществующим путём
  дала `UNUSED` + `RC=1` (дефект остался незакрытым) ⇒ fail-closed, правильно.

**C-1 (правка, не блокирующее): запись G2 без `links=` легализует всё.** `load_allowlist` оставляет
`links=None`, а проверка обёрнута в `if want is not None`. tmp: файл с **двумя** `dir_missing`, запись
`G2⇥a/b/p.py⇥причина без links` → `RC= 0`. Сейчас в файле таких записей нет (проверено: `все G2 с links= True`),
но ровно эту дыру (`широкая маска`, замечание 6 r2) §5 и требовал закрыть — закрывать надо падением:
`links is None` для G2 → `ALLOWLIST_MALFORMED` + RC=1.

**C-2 (правка, не блокирующее): невалидный K роняет гейт трейсбеком.** `links=abc` →
`ValueError: invalid literal for int()` из `load_allowlist` (ядро, не отчёт). RC ненулевой (fail-closed),
но вместо внятной строки — traceback; лучше `SystemExit("gate_allowlist.txt: links=abc не число")`.

**C-3 (косметика): причина со `=` теряется у G1/G6.** `if "=" in extra and not reason: meta[...] = …`
проглатывает 3-е поле, если в тексте есть `=`: tmp-запись `G1⇥t.py⇥причина с равно X=2` →
`{'gate':'G1','path':'t.py','links':None,'reason':''}`. На RC не влияет (G1/G6 причину не читают), но
поле «причина» — это contractual requirement §5, и в двух из трёх гейтов оно молча обнуляется.
В реальном allowlist G2-причины со `links=` внутри не встречаются (проверено: 0), так что ложных STALE нет.

**C-4 (не блокирующее, дизайн):** запись G6 ключ-по-пути легализует **любой рост** дефекта в этом файле:
tmp — `{"a": NaN}` (1 значение) и `{"a": NaN,"b":[NaN,NaN,NaN]}` (4) дают один и тот же `RC=0`,
`allowlisted=1`. Для G6 это прямо разрешено §5 («links= не нужен»), но в отличие от G2 здесь нет
аналога `links=K`: завтрашний файл с 192 → 19 200 NaN гейт пропустит. Дёшево закрывается `values=<N>`
по образцу `links=<K>`.

## D. Ложные срабатывания и пропуски G2 — **одна ложная ссылка из 184 и один блокер-пропуск**

**D-1. Три случайные G2-записи — честные** (запись не маскирует баг гейта):

```
experiments/e41_50/exp45b_analysis.py:28-29  HERE=dirname(abspath(__file__)); RES=join(HERE,"..","results",… )
experiments/e61_70/exp61_lfm3.py:18,19,144   join(HERE,"..","results", …)
experiments/e51_60/exp57_perdomain.py:78     join(HERE,"..","results","exp57_perdomain.json")
$ test -d experiments/results  →  НЕТ
$ ls results/exp45b_leaf_table.json.gz results/exp48b_lfm3_gen_kinematics.json results/exp57_perdomain.json
   → все три реально лежат в results/ (1.17 МБ, 46 КБ, 2.7 КБ)
```

Гейт печатает ровно `experiments/results/…` как цель — т.е. после реорга `d6ab76b` скрипты читают/пишут
в несуществующий каталог, а артефакт живёт на уровень выше. Записи легальны.

**D-2. Регрессия вложенного `dirname` — закрыта.** tmp (`<U>/deep/a/b/c/pN.py`), считается **число**
`dirname`, а не глубина файла:

| идиома | получено |
|---|---|
| `join(dirname(dirname(abspath(__file__))), "results","x.json")` | `deep/a/b/results/x.json` — **найдено**, dir_missing |
| алиас 2-го уровня `A=dirname(abspath); B=join(A,"..",".."); join(B,…)` | `deep/a/results/y.json` — **найдено** |
| 3× `dirname` подряд (inline) | `deep/a/results/w.json` — **найдено** |
| inline `join(dirname(abspath(__file__)),"..","results",…)` | `deep/a/b/results/ok.json` — **найдено** |
| `Path(__file__).resolve().parent.parent / "results" / "z.json"` | **НЕТ ССЫЛКИ — пропуск (D-3)** |

**D-3 (БЛОКИРУЮЩЕЕ). Pathlib-идиома не сканируется, хотя docstring и ТЗ §6.3 обещают обратное.**
Цикл-перечислитель в `scan_file` — `for node in ast.walk(tree): if not isinstance(node, ast.Call) …`
и дальше фильтр `fname.endswith("join") or fname.endswith("Path")`. Значит кандидатом может быть
только **вызов**; выражение `A / "results" / "x.json"` (верхнеуровневый `ast.BinOp/Div`) кандидатом не
становится никогда. `ev()` деление поддерживает, но только когда оно лежит **внутри** аргумента
`join`/`Path`. Соло-цепочка `ROOT/"results"/…` не перечисляется: единственный Call там —
`Path(__file__)`, он резолвится в сам `.py`-файл, тот существует → `continue`.

Измерено моим расширением сканера (переиспользую `gate_paths.ev/build_env/SENT`, добавив кандидатов
`BinOp/Div`) по реальным `experiments/`: **132 дополнительные ссылки, из них 95 `dir_missing`,
в 16 файлах, которых нет в allowlist.** Пример (проверен чтением, резолвинг гейта корректен —
`parent.parent` от `experiments/e71_80/x.py` = `experiments/`, а не корень):

```
experiments/e71_80/exp76_eigenmode_identity.py:15-16  ROOT = Path(__file__).resolve().parent.parent
                                                      D = ROOT/"results"/"e64"/"tpu"
   → experiments/results/e64/tpu/…  (нет; реальный артефакт — results/e64/…)   [гейт молчит]
experiments/e71_80/exp72c_tmpl_min.py:16,17,63        → experiments/results/e72c/…  [гейт молчит]
```

Почему это блокер, а не косметика: (1) docstring гейта и ТЗ §6.3 прямо перечисляют
`Path(...).parent` и `/`-оператор как **поддерживаемые** — утверждение ложно, проверено импортом;
(2) нижняя граница класса занижена: печать `dir_missing_links=184` при фактических ≥279 —
§6 требует «не меньше пробера», но и пробаp страдает той же дырой, значит оба врут одинаково;
(3) 33 файла в `experiments/` уже используют `Path(__file__)` — то есть класс возвращается именно
через pathlib, и гейт его не видит. Чинить: в перечислителе добавить кандидатов
`isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)` (4 строки), затем перепинить allowlist
(+16 записей с `links=K`) и приёмочный лог. Пока этого нет — G2 не «слабее пробера», а **равен** его
слепоте.

**D-4 (правка, не блокирующее). 1 ложная `DIR_MISSING` из 184.** §4 считает отсутствующий
каталог-родитель объективным; он объективен только если скрипт сам его не создаёт. Измерено
(то же расширение сканера, ветка `makedirs`): **30 из 184** ссылок ведут в каталог, который этот же скрипт делает
`os.makedirs(..., exist_ok=True)`. 29 из них всё равно битые (`experiments/results/…`) — скрипт
просто создаст мусор не там, где надо, дефект настоящий. Но одна ведёт в **правильный** корень:

```
experiments/e51_60/exp56_look.py:24-25  OUT = join(HERE,"..","..","results","e56"); makedirs(OUT, exist_ok=True)
                          :132          dump(open(join(OUT,"e56_look.json"),"w"))
$ ls -d results/e56 → No such file or directory        → гейт: DIR_MISSING (блокирует)
```

Артефакт просто ещё не писали — ровно тот случай, который §4 для `file_missing` разрешает
(«скрипт вправе писать артефакт, которого ещё нет»). Мера: если в том же файле есть `makedirs`
предка цели → `INFO`, не `DIR_MISSING`. Сегодня это не валит работу (файл под allowlist-записью),
поэтому — не блокирующее; но это единственная известная ложная ветка, и она растёт вместе с числом
новых скриптов.

**D-5. Чего G2 не видит — измерено, и чем это опасно.** tmp-пробы, все «ПРОПУСК»:
`f"{A}/results/f.json"`; `os.environ.get(...)` внутри join; `Path(__file__).parents[2]` (Subscript);
`os.path.realpath(...)`; конкатенация `A + "/../results/…"`; путь, возвращённый функцией
(`def root(): return dirname(abspath(__file__))`). Плюс `build_env` — ровно 3 прохода ⇒
алиасы глубже 3 уровней не резолвятся. Docstring честно объявляет только getattr/f-строки/JSON/env/CLI;
`realpath`, конкатенация, return-из-функции и `parents[k]` — необъявленные дыры. Для роли гейта
(«не дать после реорга писать не туда») опасно ровно одно — pathlib (D-3), потому что это живой
синтаксис новых скриптов; остальные идиомы в `experiments/` не встречаются массово.

**D-6.** Область G2 = только `experiments/`; прогон `AREAS=('tools',)` даёт **0 файлов со ссылками**,
так что потери покрытия сегодня нет (но `tools/` и `prism/`гейт не сторожит — в ТЗ так и записано).

## E. Числа и провенанс

| число | моя команда | получено | совпало |
|---|---|---|---|
| G1 `test_named` | `./tools/gate_all.sh` → `grep "^G1:"` | `test_named=7` | **нет** — у ТЗ 6; расхождение объяснимо (см. E-1) |
| G1 `collected` | та же печать | `collected=18` | **нет** — у ТЗ 11; те же 7 тестов `tools/test_gates.py` |
| G1 в границах ТЗ §2 | `.venv/bin/python -c "g.AREAS=('experiments',);g.main()"` | `test_named=6 collected=11 dead=0 dead_allowlisted=5` | **да, ровно ТЗ** |
| G1 `dead_allowlisted` | `grep "^G1:"` | `5` | **да** (в ТЗ §5 таблица устарела: «G1 \| 2 записей»; §2 уже говорит «мертвы 5 из 6») |
| «мёртвых тест-файлов 5 из 6» | `grep -cE '^[[:space:]]*def test_'` по 6 файлам | 0,0,0,0,11,0 → мертвы 5, жив `at8/test_verdict_defects.py` (11) | **да, r2c прав** |
| G2 `dir_missing_links` | `grep "^G2:"` + `sum(links)` из allowlist | `184` = 184 | **да** |
| G2 `dir_missing_files` / `allowlist_entries` | та же печать | `69` / `69` | **да** |
| G2 `file_missing_links` | та же печать vs `paths_sym_scan.json` | `42` = by_kind.file_missing.refs 42 (files 31) | **да** |
| G6 `canon_files` / `canon_mb` | печать + независимый `glob` | `435 / 172.7` = glob 435, 172.7 МБ | **да** |
| G6 store-исключение | независимый glob | всего 480 − store 45 (425.8 МБ) = 435 | **да** (числа ТЗ 45/425.8 МБ подтверждены) |
| G6 `invalid` / `nonfinite_files` / `nrows_mismatch` | печать + свой пересчёт рекурсией | `1 / 5 / 0` = 1, 5 (206 значений), 0 | **да** |
| `.jsonl`/`.tar.gz` в каноне | `sum(1 for x in canon …)` | 0 и 0 | **да** |
| время | `time ./tools/gate_all.sh` | 43.4 с (2-й прогон total=44 с); лог приёмки: 49 с | **да**, ≤120 с |
| приёмочный лог: пины | `grep -n "sha256\|paths_sym" results/_audit_checks/gate_all_2026-11-20.log` | 6 sha256 гейтов + `paths_sym_scan.json` + `paths_sym_probe.py` | **да** (§6.4) |
| приёмочный лог: `allowlist_unused` | `grep -oE "^G[0-9]: .*"` в логе и в моём прогоне | есть у **G1** и **G6**, **нет у G2** | **частично** (E-2) |
| воспроизводимость вывода | `diff <(grep DIR_MISSING лог) <(grep DIR_MISSING мой_прогон)` | `ИДЕНТИЧНО (184 строк)`; INFO — идентично; DEAD_TEST/NONFINITE/INVALID — идентично | **да** |

**E-1 (косметика → правка в ТЗ, не в коде).** Печать `test_named=7 collected=18` против «6/11» в ТЗ §2 —
это не баг кода, а следствие того, что §3.1 велел области `experiments/ + tools/`, а сам дизайн-тест
лежит в `tools/` (1 файл, 7 тестов; 6+1=7, 11+7=18). Проверено: с `AREAS=('experiments',)` гейт печатает
ровно 6/11. Но §4 требует форму сводки `collected=<N> errors=<N> dead_allowlisted=<N>` с ожиданием
`11/0/2` — код печатает `collected=… dead=… dead_allowlisted=…` (поля `errors=` нет, ожидание «2»
давно 5). Either/both: добавить `errors=` в печать или переписать §4 под фактический формат; держать
расхождение нельзя, потому что §6.1 велёт в коммит-сообщение класть **печать**, а ревьюер сверяет с §4.

**E-2 (правка, не блокирующее): у G2 нет счётчика `allowlist_unused=`** — замечание 6 r2b закрыто для
G1 и G6, но не для G2, т.е. для самого большого allowlist (69 записей) «мусорная запись» видна только
как строка в потоке, а не как число в сводке/пине. Одна строка в `print(f"G2: …")`.

**E-3 (правка): G2 не печатает `scanned_files`/`refs_total`.** §6 требует «воспроизвести = не меньше
352 файла / 566 ссылок», но по сводке этого проверить нельзя — видно только `files_with_refs=86`
(это файлы с **битыми** ссылками). Нужен `scanned_files=<N> refs_total=<M>`, иначе «не меньше» —
непроверяемое утверждение.

## F. Качество кода

* **Импорты (требование «гейт сам не тянет torch/numpy») — выполнено.** `grep -n "^import\|^from"`:
  `gate_collect` — os, re, subprocess, sys, time; `gate_paths` — ast, os, sys, time;
  `gate_artifacts` — glob, gzip, json, math, os, sys, time. Ни torch, ни numpy, ни transformers.
* **Сети и побочных записей нет.** `grep "urllib\|requests\|socket\|open(.*\"w\"\|makedirs\|os.replace"`
  по трём гейтам и агрегатору → ноль (единственный `subprocess` — pytest-подпрогон в G1).
  Файлы в `results/` со свежим mtime, которые я увидел (`AT2e/at2e_smoke_r4.json`, `AT8/AT8_2b_*.json`),
  —mtime чужих прогонов этой же сессии/воркеров (18:27, 18:31; гейты я гонял в 18:2x и RC=0, и в
  `git status` они помечены как ` M` ещё до моего ревью), гейтами не создаются.
  `__pycache__` от pytest-сборов игнорируется (`.gitignore:2:__pycache__/`), `.pytest_cache` не
  появляется — `-p no:cacheprovider` реально работает.
* **F-1 (правка) — `except Exception` в G6 не проглатывает, но ошибочно классифицирует и легализует.**
  `chmod 000 results/locked.json` → `INVALID results/locked.json (PermissionError)` и **RC=1** —
  то есть ошибка прав/диска НЕ молчит. Плохо другое: та же ветка делает `allowed_hits.append(rel)`,
  поэтому для любого из 6 allowlisted файлов нечитаемость (`EACCES`, отмонтированный `/data`)
  зеленеет как «известный INVALID». Правка: `except (OSError, UnicodeDecodeError)` → отдельный
  `UNREADABLE`, вне allowlist и всегда блокирующий; `json.JSONDecodeError`/`gzip.BadGzipFile` → INVALID.
* **F-2 (правка) — дублирование `load_allowlist` уже дало три разных поведения.** Копии 25/22/17 строк,
  различий 11–21 строка между каждыми двумя. Объём сам по себе терпим, но копии разошлись
  семантически: G1/G6 теряют `reason` при `=` в тексте (C-3), G2 падает трейсбеком на `links=abc`
  (C-2) и молча легализует без `links=` (C-1). Одна общая `gate_allowlist.load(gate_id) -> [(path, links, reason)]`
  снимает все три класса разом. Держать три копии — осознанный выбор только если он задокументирован;
  сейчас нет.
* **F-3 (косметика) — мёртвый код:** `import sys` в `gate_paths.py` и `gate_artifacts.py`
  (`grep -c "sys\." = 0` в обоих); параметр `path=None` во всех трёх `load_allowlist` не передаётся
  ни из одного вызовщика; `links` и `reason`, которые G1 парсит и не использует.
* **F-4 (косметика) — несогласованность docstring/кода в G1:** docstring «бюджет 60 с на гейт»,
  код `TIMEOUT_S = 120` на **один файл** (×7 файлов = 840 с).
* **F-5 (не блокирующее, но в документацию): G1 исполняет module-level код.** `pytest --collect-only`
  импортирует модуль, а allowlisted `at8/test_at8_2_cells.py` и `test_at8_2_verdict.py` — это
  module-level вычисления (`sys.path.insert`, `classify_cell(...)`, `cells = cells8(...)`), они
  исполняются при каждом прогоне гейта. Проверено: записи файлов ни в одном из 5 allowlisted файлов
  (`write-open=0 dump=0 makedirs=0`), но память/CPU — реальные: `e31_40/test_exp39f_math.py`
  15.5 с и 985 МБ RSS на один сбор. Отсюда же вся стоимость G1 (26.8 с). Это плата за «обход по имени»,
  её надо записать в docstring рядом с бюджетом.
* **F-6 (косметика) — `artifact_io.dump_json_atomic` пока без потребителей**: `grep -rln
  "artifact_io\|dump_json_atomic"` → только сам модуль и `test_gates.py`. По ТЗ переход существующих
  скриптов — вне scope, так что это не мёртвый код, а незакрытый хвост (12 строк на месте,
  `allow_nan=False` + `os.replace` + fsync подтверждены тестом 7).
* **F-7 (косметика) — тестовые дыры** (сводно из A): нет ни одного теста на `ALLOWLIST_UNUSED`, нет
  сквозного теста «`file_missing` → RC=0 через `main()`» (тест 2 зовёт `scan_file`), нет теста на
  нечитаемый файл в G6. Все три ветки я проверил вручную — и все три ведут себя правильно.

## Новые замечания

1. **[блокирующее] `gate_paths.py:117-124` — `/`-оператор pathlib не является кандидатом, вопреки
   docstring (строки 10-13) и ТЗ §6.3.** Перечислитель принимает только `ast.Call` с именем
   `*join`/`*Path`; `ROOT/"results"/x` — верхнеуровневый `ast.BinOp/Div`, он не перечисляется никогда
   (единственный Call в цепочке резолвится в сам `.py`, он существует → `continue`). Измерено:
   +132 ссылки, **95 `dir_missing` в 16 файлах**, ни одного в allowlist (`exp76_eigenmode_identity.py:16`,
   `exp72c_tmpl_min.py:16-17,63` и др.). Чинить: в цикл `for node in ast.walk(tree)` добавить
   `or (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div))` в условие-фильтр (_ev уже умеет
   делить_), затем перепинить allowlist (+16 записей с `links=K`) и приёмочный лог; либо — честнее —
   вычеркнуть `/`-оператор из docstring и из §6.3 и признать границу. Оставлять «заявлено ≠ сделано»
   нельзя: ровно на этом обещании держится вывод «G2 не слабее символического пробера».
2. **[блокирующего уровня нет, но близко] `gate_paths.py:55-59` — запись G2 без `links=` легализует
   любое число дефектов.** `links=None` → `if want is not None` пропускает проверку; tmp-проверка:
   файл с 2 `dir_missing` + запись `G2⇥path⇥причина` → `RC=0`. Все 69 текущих записей с `links=`
   (проверено), поэтому сегодня не эксплуатируется. Правка: `links is None` для G2 →
   `ALLOWLIST_MALFORMED` + RC=1 (замечание 6 r2 закрыто наполовину).
3. **правка — `gate_artifacts.py:97-101` нечитаемый файл легализуется allowlist'ом**
   (`chmod 000` → `INVALID … (PermissionError)`; если путь в allowlist → RC=0). Отделять OSError-класс
   от JSONDecodeError (`UNREADABLE`, всегда блокирующий).
4. **правка — `gate_artifacts.py` без аналога `links=K`:** запись на файл легализует рост числа
   нефинитных значений (1 → 4 значения, RC=0). Для 5 легаси-файлов с 192 значениями это открытая дверь.
5. **правка — `gate_all.sh:11-14`: бюджеты §3.4 напечатаны, но не исполняются** (нет `timeout`);
   `gate_collect.TIMEOUT_S = 120` на один файл против docstring «60 с на гейт» и худшего случая 840 с.
6. **правка — сводки не совпадают с §4/§6 в трёх местах:** G1 печатает `dead=` вместо требуемого
   `errors=`; у G2 нет `allowlist_unused=<N>` (замечание 6 r2b); G2 не печатает `scanned_files`/`refs_total`,
   из-за чего «воспроизвести не меньше 352 файлов / 566 ссылок» непроверяемо по печати.
7. **правка — ложная `DIR_MISSING` на скрипте, который сам создаёт каталог** (`exp56_look.py:132`,
   1 ссылка из 184; ещё 29 self-made, но с битым корнем → там дефект настоящий). Понижать до INFO,
   если предок цели создаётся `makedirs` в том же файле.
8. **правка — три копии `load_allowlist` разошлись поведению** (C-1/C-2/C-3): общая функция на
   `tools/gate_allowlist.py` снимает сразу три класса ошибок.
9. **косметика —** мёртвые `import sys` в `gate_paths.py`/`gate_artifacts.py`, мёртвый параметр
   `path=None` во всех трёх парсерах, `links`/`reason`, которые G1 парсит и не читает; тестовые дыры
   (нет теста на `ALLOWLIST_UNUSED`, на сквозной `file_missing → RC=0`, на нечитаемый файл в G6);
   `artifact_io.dump_json_atomic` без потребителей (по ТЗ — вне scope).

## VERDICT: REVISE

Гейты падают по-настоящему (подтверждено 7 дизайнтестами + 6 моими tmp-сценариями), RC-семантика §4
и allowlist-маска с `links=K` работают, все числа G2/G6 сходятся с ТЗ и с `paths_sym_scan.json`,
ложных срабатываний, валящих нормальную работу, — ноль. Блокирующее одно (замечание 1): заявленная
в docstring и §6.3 поддержка `/`-оператора не реализована, и за ней прячутся 95 `dir_missing`-ссылок
в 16 файлах — то есть вывод «G2 ≥ пробера» держится на том, что оба слепы одинаково. Лечится
4 строками в перечислителе + перепином allowlist; либо вычёркиванием обещания из docstring/ТЗ.

REVIEW_GATES_R1_DONE
