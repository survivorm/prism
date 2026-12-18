# PRISM_PKG рефакторинг — ревью R1

Независимое ревью механического рефакторинга `prism/` → `prism/{core,model,infra}/`
(38 модулей, переписывание импортов, без шимов). Reviewer: headless R1.
Дата: 18.12. cwd = /home/survivor/work/prism.

## Вердикт

**REVISE.** Сам переезд (раскладка, ленивая таблица, fallback, __file__-глубины,
Kaggle-механика) выдержан корректно и проверен по всем 8 заданиям. Но переписывание
импортов неполное: regex-гейт задания 1 (`from prism.<mod> import`) ловит только
импортные строки, и **file-pinned spec-лоады по старым плоским путям на диске**
(`spec_from_file_location(..., ROOT/"prism"/"explog.py")`) уцелели в 13 файлах —
в т.ч. в LIVE-инструменте `tools/g8_gate.py:105`, который при запуске упадёт с
`FileNotFoundError` (модуль переехал в `prism/infra/docs_number_gate.py`).

## Находки

### MAJOR-1: `tools/g8_gate.py:104-105` — live-путь на старый файл (гейт G8 падает)

```python
"module": "prism/docs_number_gate.py",                       # строка 104 (метаданные)
"module_sha": sha256_file(REPO / "prism" / "docs_number_gate.py"),  # строка 105
```

Файла `prism/docs_number_gate.py` на старом уровне нет (переехал в
`prism/infra/docs_number_gate.py`) — `sha256_file` при сборке meta упадёт с
`FileNotFoundError`, т.е. **живой гейт G8 после рефакторинга не запускается**.
Diff файла затронул только импорт на строке 23
(`from prism.infra import docs_number_gate as gate`).

Воспроизводитель: `test -e /home/survivor/work/prism/prism/docs_number_gate.py`
(→ false) либо `cd /home/survivor/work/prism && .venv/bin/python tools/g8_gate.py`
(crash на сборке meta).

### MAJOR-2: 16 file-pinned spec-лоадов по старым плоским путям (13 файлов)

Паттерн `_load(..., os.path.join(ROOT, "prism", "<mod>.py"))` /
`_load_p(name, "<mod>.py")` / `_load("prism_explog", .../"prism"/"explog.py")` —
загружают модуль по ФАЙЛОВОМУ пути; после переезда путь не существует →
`FileNotFoundError`/`ModuleNotFoundError` при любом повторном запуске скрипта.
Regex задания 1 эти строки НЕ ловит (в них нет `from prism.X import`).

| Файл:строки | Старый путь | Новый путь |
|---|---|---|
| `experiments/at8/AT8_2_R2.py:55-56` | `prism/explog.py`, `prism/nulls_and_stats.py` | `prism/infra/explog.py`, `prism/core/nulls_and_stats.py` |
| `experiments/at8/AT8_4.py:96,99` | те же | те же |
| `experiments/at8/AT8_2b.py:84,87` | те же | те же |
| `experiments/at8/AT8_3.py:100,103` | те же | те же |
| `experiments/at8/AT8_1_r2_reanalysis.py:57-59` | `json_utils.py`, `nulls_and_stats.py`, `explog.py` (через `_load_p`, база `_ROOT/"prism"`) | `prism/infra/...`, `prism/core/...` |
| `experiments/at8/AT8_1_r3_reanalysis.py:74-76` | те же | те же |
| `experiments/at8/AT8_1_threshold.py:157-158` | `field.py`, `nulls_and_stats.py` | `prism/core/field.py`, `prism/core/nulls_and_stats.py` |
| `experiments/at2/AT2.py:72`, `AT2b.py:81`, `AT2c.py:64`, `AT2d.py:75`, `AT2b_diag_c2c1.py:87` | `spec_from_file_location("prism_field", ROOT/"prism"/"field.py")` | `prism/core/field.py` |
| `experiments/at11/AT11_t110.py:36`, `AT11_t111.py:42` | `os.path.join(ROOT, "prism", "field.py")` | `prism/core/field.py` |
| `experiments/at11/at11_t111_gen_ext.py:30` | `prism/calibration.py` | `prism/model/calibration.py` |
| `experiments/_test_calib_pin.py:65` | `Path(__file__).parent.parent / "prism" / "calibration.py"` | `prism/model/calibration.py` |

Воспроизводитель:
`cd /home/survivor/work/prism && grep -rnE '"prism"\s*,\s*"(explog|nulls_and_stats|field|calibration|json_utils)\.py"' experiments/at8 experiments/at2 experiments/at11 experiments/_test_calib_pin.py`
(16 хитов); любой из скриптов при запуске упадёт на `_load`/`_load_p` строке.
Квалификация: это исторические эксперимент-скрипты (r2/r3-реанализы, AT2-линия),
но репо-культура воспроизводимости = скрипты обязаны пере-запускаться;
`_test_calib_pin.py` — само имя говорит о тестовой роли.

### MINOR-1: `prism/__init__.py:4-5` — docstring ложно обещает backward-compatibility

`Backward-compatible: ``from prism.jacobian import ...`` continues to work.`
Проверено эмпирически: `.venv/bin/python -c "from prism.jacobian import
compute_hidden_jacobian"` → `ModuleNotFoundError: No module named
'prism.jacobian'` (шимов нет — по решению оператора). Работает только
`from prism import jacobian` (fallback `__getattr__` → `prism.model.jacobian`).
Docstring обязан отражать «без шимов»-решение.

### MINOR-2: `prism/model/diagnostics.py:11-16` — same-package абсолютные импорты

`from prism.model.bridge import jacobian_gap` / `from prism.model.calibration
import (...)` / `from prism.model.jacobian import compute_jacobian_for_tokens` —
нарушают конвенцию задания 7 (same-package = относительные; сравнить
`prism/model/bridge.py:152`: `from .jacobian import bridge_objective`). Стиль
наследственный (в HEAD было `from prism.bridge import ...` — абсолютный),
рефакторинг механически подставил префикс, не конвертировав в относительный.
Воспроизводитель: `grep -n "from prism.model." prism/model/diagnostics.py`.

### MINOR-3: `prism/review.md` — удаление целых разделов §Б/§В в diff рефакторинга

Рабочий diff файла (9 insertions / 55 deletions) удаляет раздел «Б. Уровень
употребления» (статистика adoption, числа «9 с нулём вызывающих», состав лёгкого
бандла) и «В. Известные дефекты ядра» (история В1 permutation-фикса, В2
adoption-нулей, В3 dump_json_atomic) с переименованием §Г→§Б, §Д→§В и добавляет
3 строки T4.1-2 модулей. Удаление ~50 строк содержания — не механический
рефакторинг; в общем worktree возможно смешение с параллельной сессией (в том же
diff-окне лежат docs/TZ_add_4-8.md и docs/e16_review_add.md, явно SB11-линии).
Требует подтверждения оператора: осознанная чистка карты или чужие правки в
этом же worktree. Воспроизводитель: `git diff -- prism/review.md`.

### NIT-1: `AGENTS.md:53` — устаревший путь

`... + prism/backend.py — AT2c: B.matmul/B.eigh/B.svd_top` — модуль теперь
`prism/model/backend.py`.

### NIT-2: `prism/__init__.py:38` — stale-комментарий «73 имени, 15 модулей»

Таблица `_LAZY` сейчас = 77 записей (73 + 4 lopo-имена), модулей = 38 в трёх
пакетах. Рефакторинг правил именно эту таблицу — комментарий обязан был
обновиться. (Staleness частично до-рефакторинговая: 73 уже не считало lopo.)

## Проверенные задания

1. **Полнота переписывания — выполнено.** Grep задания 1: 8 хитов, ВСЕ
   не-живые: `experiments/e31_40/exp39m_flat_ptq.py:85` (комментарий),
   `tools/gate_core_import.py:36` (комментарий) и `:119`,
   `tools/run_one_preflight.py:124,127`, `tools/test_gates.py:685,692`
   (строки-fixture, допустимы по ТЗ), `kaggle_kernel/build_kernel.py:155`
   (docstring). Живых `from prism.<flat> import` вне prism/ = 0. Добавленная
   проверка: в диффе НЕТ ни одной добавленной строки со старым плоским путём
   (`git diff ... | grep "^\+.*from prism\.(field|...)" ` = пусто). **Но**
   file-pinned spec-лоады по старым ФАЙЛОВЫМ путям уцелели → MAJOR-1/MAJOR-2
   (regex задания 1 по построению их не видит).
2. **Раскладка — выполнено.** `prism/core` = 17 файлов, `prism/model` = 13,
   `prism/infra` = 8 (итого 38); каждое имя сверено с §3.2
   `docs/dynamic/PRISM_PKG_PROPOSAL.md` (core: field/p_algebra/operator_checks/
   cheap_invariants/behavior/nulls_and_stats/permutation/tag/svd_bundle/kinetic/
   topology/transport/profiles/invariants/lopo + masplit/surrogates; model:
   jacobian/calibration/esg/spectral/bridge/dose/interventions/jstruct/holonomy/
   noise/backend/exp38_hi_common/diagnostics; infra: explog/json_utils/
   artifact_io/cache/cache_io/pipeline/layer_selection/docs_number_gate).
   На старом уровне `prism/` только `__init__.py` + `review.md` + 3 каталога.
3. **Семантика диффа — выполнено.** `git diff --numstat`: асимметричные (+/−)
   строки только в 7 файлах, все объяснимы: `prism/__init__.py` (91+/86− —
   таблица+fallback), `prism/core/field.py` (39+/0− — чистые ДОБАВЛЕНИЯ
   T4.1-2: smooth_ma/loopy_flag), `prism/core/invariants.py` (114+/0− —
   T4.1-2 known-answer + мутационные пары, 3 новые `from .X import`),
   `prism/model/backend.py|calibration.py|exp38_hi_common.py` (маркерные циклы
   pyproject.toml — см. задание 5), `prism/review.md` (→ MINOR-3). Во всех
   остальных 169 файлах правки 1:1 = подстановка токена пути в импортной строке;
   noqa-комментарии сохранены. Спот-чеки всех 6 рискованных файлов пройдены:
   `exp52e_amp_axis.py` — BLAS-pin цикл (строки 18-22) ДО `import numpy`(27)/
   `torch`(28), правка только строка 37; `AT8_7_xmodel_early_r3.py` —
   `sys.path.insert(0, _HERE)` строка 103 → `import at8_7_feas` строка 105 →
   `from prism.infra.explog` строка 116 (порядок сохранён); `exp38a_uhat_dynamics.py`
   (59→61-62) и `exp38c_degeneracy_preflight.py` (55→57) — `sys.path.insert` до
   локальных импортов; `tools/g8_gate.py` — `import artifact_io` строка 23 ПОСЛЕ
   `sys.path.insert(0, str(REPO/"tools"))` строка 21; `e16s_sb9_smoke_n8.py` —
   mid-file `from prism.model.dose import ...` строка 191, комментарии r1/r2
   (189-190) на месте, mid-file статус сохранён.
4. **`prism/__init__.py` — выполнено.** (а) AST-разбор: 77 записей, значений
   без точки = 0 (model=51, infra=16, core=10); (б) fallback `__getattr__`
   пробует `("", "core.", "model.", "infra.")` — подтверждено diff'ом; (в)
   ручной прогон: `False / prism.model.esg / prism.core.lopo / prism.infra.
   artifact_io` — точно по ожиданию. Побочная находка: docstring обещание
   backward-compat без шимов ложно → MINOR-1.
5. **Три __file__-глубины — выполнено.** Маркерный цикл (pyproject.toml) сходится
   в `/home/survivor/work/prism` за 2 шага для всех трёх файлов
   (`prism/model/backend.py::_pslib`, `prism/model/calibration.py::_default_pin_dir`,
   `prism/model/exp38_hi_common.py::REPO`). `calibration.py` сохраняет
   `try: Path(__file__) except NameError: return None` (Kaggle-flattening-поведение
   не хуже прежнего: NameError → None). `backend.py::_pslib` без NameError-guardа —
   но прежняя версия (`Path(__file__).resolve().parents[1]`) тоже падала бы
   NameError без `__file__`: поведение идентично.
6. **Kaggle-механика — выполнено.** (а) `prism_mods` (строка 424) =
   `prism.model.jacobian/bridge/esg/calibration` + `prism.infra.cache_io/
   layer_selection` ✓; (б) `strip_prism_imports` эмпирически: срезает
   `from prism.model.jacobian import X`, `import prism.infra.explog`,
   multi-line paren-блок; НО не срезает голую форму `from prism import X`
   (не начинается с `from prism.`) — на неё смотрит guard
   `assert_no_bare_prism` (regex `from\s+prism[.\w]*\s+import` её ловит), т.е.
   защита многослойна и жива; (в) `prism/model/bridge.py:152`
   `from .jacobian import bridge_objective` — `strip_local_imports` строит
   префиксы `"from .{n} import"` для `inlined_names` (включает `jacobian` из
   prism_mods) → срезается при инлайне ✓; (г) `pytest tests/
   test_kernel_calib_pins.py tests/test_prism_lazy_init.py -q` = **6 passed**
   (.venv/bin/python; системный python3 без pytest).
7. **Конвенция внутри prism/ — выполнено с находкой.** Абсолютные
   `from prism.<pkg>.<mod> import` внутри prism/: `prism/infra/pipeline.py:33`
   (`from prism.model.interventions import EditSpec` — ожидаемый cross-package
   ✓), `prism/core/tag.py:24` (self-импорт — допущен ТЗ ✓), И
   `prism/model/diagnostics.py:11-16` — same-package абсолютные (bridge/
   calibration/jacobian) = находка → MINOR-2. Все остальные intra-package
   импорты — относительные (6× `from .X`-форм в core/model/infra).
8. **Отсутствие шимов — выполнено.** На старом уровне `prism/` нет ни одного
   `<mod>.py`; `prism/core/__init__.py`, `prism/model/__init__.py`,
   `prism/infra/__init__.py` существуют и **все 0 байт** (пакетные init, не
   шимы). Fallback `__getattr__` не маскирует отсутствие переезда: `from prism
   import artifact_io` резолвится в `prism.infra.artifact_io` (проверено
   заданием 4(в)).

## Итог

Ядро рефакторинга (переезд 38 модулей в core/model/infra, ленивая таблица 77
имён, трёхуровневый fallback, маркерные pyproject.toml-циклы, Kaggle-инлайн,
отсутствие шимов) — выдержано и подтверждено заданиями 1-8. REVISE из-за двух
MAJOR: (1) `tools/g8_gate.py:105` — живой гейт указывает на несуществующий
`prism/docs_number_gate.py` и не запускается; (2) 16 file-pinned spec-лоадов по
старым плоским файловым путям в 13 файлах (AT2/AT8/AT11-семейства +
`experiments/_test_calib_pin.py`) — любой повторный запуск этих скриптов падает.
Оба промаха одного класса: механика переписывания опиралась на regex
`from prism.<mod> import` и не покрывала файловые пути в `spec_from_file_location`
/ `Path(...) / "prism" / "<mod>.py"`. Правка = подстановка префикса `core.|model.|
infra.` в 17 строках (16 spec-лоадов + g8_gate.py:104-105). Плюс MINOR-1/2/3
(docstring-обещание без шимов, absolute-импорты diagnostics.py, удаление §Б/§В
из review.md — требует подтверждения оператора) и 2 NIT (AGENTS.md:53,
stale-комментарий в prism/__init__.py:38).

Вердикт: **REVISE** (MAJOR-1 и MAJOR-2 блокируют «все импорты переписаны»;
основа переезда к слиянию готова).

VERDICT: REVISE
REVIEW_PKG_REFACTOR_R1_DONE
