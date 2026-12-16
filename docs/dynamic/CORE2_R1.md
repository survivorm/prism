# CORE2_R1 — `import prism` сделан лёгким (PEP 562)

**Кто доделывал.** Ран `12eac047` (prism-runner, `obleth/qwen3.8-flash-next:low`) умер по
лимиту 1800 с на этапе прогонов тестов, оставив код и тест написанными и **без отчёта**.
Замеры, мутационную пару, пачку тестов и этот отчёт делает родитель; код ребёнка принят
после проверки, а не на веру. Коммит кода — `a5a52265` (раньше этого отчёта, как требует
G7: сначала коммит, потом артефакт/отчёт).

## Зачем

Перенос `dump_json_atomic` в ядро (`95f318aa`) был правильным по структуре (один экземпляр
кода, `tools/artifact_io.py` — тонкий shim), но сломал импорт в лёгком окружении, потому что
`prism/__init__.py` был eager: он тял `.bridge/.esg/.jacobian/.calibration/...`, а те — torch
и datasets. Замер родителя до начала работ: 5.01 с / 4409 модулей / torch=True; независимое
подтверждение с другим числом принёс G9-ран: `from prism.X` = 13.5 с под нагрузкой, из-за чего
сам гейт G9 отказался импортировать ядро (четверть бюджета 60 с).

## До/после (оба замера — мой прогон 16.12, способ: `cp` файлов, без `git checkout`)

```
$ cp /tmp/core2_old_init.py prism/__init__.py && .venv/bin/python -c \
    "import time,sys; t=time.time(); import prism; print('%.2f с, модулей %d, torch=%s' % \
     (time.time()-t, len(sys.modules), 'torch' in sys.modules))"
  ДО (eager, HEAD):    12.65 с, модулей 4409, torch=True
$ .venv/bin/python -c "exec(open('/tmp/noheavy.py').read()); \
    from tools.artifact_io import dump_json_atomic; print('OK')"
  ДО: ModuleNotFoundError: NO torch В ЛЁГКОМ ОКРУЖЕНИИ (имитация Kaggle-light)

$ cp /tmp/core2_new_keep.py prism/__init__.py  # ленивый
  ПОСЛЕ:                0.01 с, модулей   75, torch=False
  ПОСЛЕ noheavy:        dump_json_atomic: OK
```

Отношение по времени — 1265×, по модулям 4409 → 75. `/tmp/noheavy.py` — MetaPathFinder,
отказывающий `torch/datasets/transformers` (имитация Kaggle-light, где их не ставят).

## Публичный API и громкость ошибки

* Таблица `_LAZY` (73 имени, 15 модулей) получена ребёнком ast-разбором старой версии файла
  (`git show HEAD:prism/__init__.py`), а не переписыванием руками.
* Моя сверка: `ast`-список имён старого `__init__` = **73**, `not hasattr(prism, name)` = **0**.
* Ошибка в лёгком окружении называет и символ, и модуль:
  `ModuleNotFoundError: prism.compute_jacobian_for_tokens lives in prism.jacobian,
  whose own import failed: NO torch ...` — это ровно то, ради чего в докстринге стоял
  NOTE «намеренно не лениво» (глубокий NameError вместо внятного отказа); NOTE не стёрт,
  помечен `ПЕРЕСМОТРЕНО 16.12` с обеими причинами и числами.

## Тесты и мутационная пара (обязательная половина — «умеет падать»)

`tests/test_prism_lazy_init.py` (ребёнок): **(a)** лёгкий импорт + рабочий dump,
**(b)** `ModuleNotFoundError` с именем символа и модуля, **(c)** полный резолв публичного API,
**(d)** встроенная мутационная пара маршрута. Прогон: `4 passed in 17.94 s`.

Моя отдельная мутация (не та, что в тесте) — одна строка в таблице маршрутизации:
```
$ # "jacobian_gap": "bridge"  ->  "jacobian_gap": "bridge_TYPO"   (1 запись)
$ .venv/bin/python -m pytest tests/test_prism_lazy_init.py -q
FAILED tests/test_prism_lazy_init.py::test_c_public_api_fully_resolves
1 failed, 3 passed in 16.34 s
$ cp /tmp/core2_new_keep.py prism/__init__.py && ... -> 4 passed in 17.94 s
```
То есть потеря любого имени API падает тестом, а не молчаливым `AttributeError` в чужом прогоне.

## Пачка тестов, дёргающих prism (30 файлов) — и доказательство, что падение не моё

| вариант `__init__` | результат |
|---|---|
| ленивый (рабочий) | `1 failed, 330 passed, 10 skipped` за 253.71 с |
| eager (HEAD) | `3 failed, 328 passed, 10 skipped` за 296.77 с |

Общее падение — `tests/test_holonomy.py::test_procrustes_residual_formula`
(`assert 1.12…`): воспроизводится **на обеих** версиях `__init__` при пачечном порядке, а по
одиночке проходит и на старом (10.70 с), и на новом (1.86 с). Значит это порядок-зависимость
существующего теста, а не следствие ленивости; на eager к нему добавляются два lazy-теста —
что и есть проверка, что они не тавтология (`test_a`, `test_d` на eager обязаны падать).

## Что остаётся открытым (долг, не «готово»)

1. `test_holonomy::test_procrustes_residual_formula` зависит от порядка внутри пачки — отдельный
   баг тестов, не этой задачи; зафиксирован здесь, чтобы не потерялся.
2. G9 теперь имеет право сам импортировать ядро (было отказом из-за 13.5 с) — перепроверить
   числами и, возможно, перевести его статистику с текстового сканера на ядро.
3. `prism/permutation.py` (`seed_schedule`), `spearman`-сверка и `invariants` — части 2–3 CORE,
   не начаты; статус реестра — `PARTIAL`, потому что опубликовавшие скрипты не переведены на
   импорт (копия осталась в скрипте).
4. Статический анализ/IDE могут не видеть атрибуты `prism.<имя>` (плата за PEP 562); `__dir__`
   реализован, `__all__` = список таблицы, так что автодополнение и `from prism import *`
   работают. Числовой проверки «все 73 имени доступны звёздочкой» в тесте нет — добавить.

**CORE2_DONE**
