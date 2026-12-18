# PROMPT: PRISM_PKG рефакторинг — ревью R1 (headless, obleth/ngenix-llm:off)

Ты — независимый ревьюер механического рефакторинга `prism/` (repo
/home/survivor/work/prism, cwd). Рефакторинг = переезд 38 модулей из плоского
`prism/` в три подпакета `prism/core/` (лёгкий бандл, pure numpy/scipy),
`prism/model/` (torch-слой), `prism/infra/` (plumbing) + переписывание всех
импортов + **без файлов-пустышек** (шимов по старым путям не должно остаться).

## ШАГ 0 (обязательно первым действием)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_PRISM_PKG_REFACTOR_REVIEW_R1.md`

## Факты (уже проверено исполнителем — перепроверяй выборочно, не всё с нуля)
- Целевая структура и раскладка модулей: `docs/dynamic/PRISM_PKG_PROPOSAL.md` §3.2
  (core=17, model=13, infra=8; `masplit.py`/`surrogates.py` — новые модули T4.1-2, в core).
- Ренеймы файлов УЖЕ в HEAD (унесло в коммит dc7f3efb параллельной сессии — общий
  worktree; это НЕ твоя проблема, флагать не надо). В рабочем дереве (git diff) —
  переписанные импорты + структурные правки.
- Исполнительские проверки: pytest tests/ = 429 passed / 10 skipped / 0 failed;
  `from prism.core.invariants import run_invariants; run_invariants(0)` = 28/28 ok;
  `import prism` не тащит torch в sys.modules; G9 rc=0.

## Проверочные задания (выполняй по порядку, записывай находки)
1. **Полнота переписывания.** Старые плоские пути в ЖИВОМ коде (не в комментариях/
   docstring-описаниях) не должны оставаться:
   `grep -rnE "from prism\.(field|p_algebra|operator_checks|cheap_invariants|behavior|nulls_and_stats|permutation|tag|svd_bundle|kinetic|topology|transport|profiles|invariants|lopo|masplit|surrogates|jacobian|calibration|esg|spectral|bridge|dose|interventions|jstruct|holonomy|noise|backend|exp38_hi_common|diagnostics|explog|json_utils|artifact_io|cache_io|cache|pipeline|layer_selection|docs_number_gate) import" experiments tools tests kaggle_kernel --include="*.py"`
   Каждый хит классифицируй: живой импорт / комментарий / docstring / строка-fixture.
   Строки-fixture (tools/gate_core_import.py:119, tools/run_one_preflight.py:124,127,
   tools/test_gates.py) — текст для regex-гейта, глубине-независимы: допустимы.
2. **Раскладка.** Все 38 модулей на месте по §3.2 предложения:
   `ls prism/core prism/model prism/infra` + сверить каждый файл с назначением.
   Пустых `prism/<mod>.py` на старом уровне быть не должно (в `prism/` остались
   только `__init__.py`, `review.md` и 3 каталога).
3. **Семантика диффа.** `git diff -- experiments tools tests prism kaggle_kernel`
   (строки, не renames): каждая правка = подстановка токена пути в импортной строке,
   НИКАКОГО переноса строк, удаления комментариев/noqa. Спот-чеки самых рискованных
   файлов (порядок строк обязан сохраниться):
   - `experiments/e51_60/exp52e_amp_axis.py` — BLAS-pin цикл ДО `import numpy/torch`;
   - `experiments/at8/AT8_7_xmodel_early_r3.py` — `import at8_7_feas` ПОСЛЕ `sys.path.insert(0, _HERE)`;
   - `experiments/e31_40/exp38a_uhat_dynamics.py`, `exp38c_degeneracy_preflight.py` — `sys.path.insert` до локальных импортов;
   - `tools/g8_gate.py` — `import artifact_io` ПОСЛЕ `sys.path.insert(0, str(REPO / "tools"))`;
   - `experiments/e16/e16s_sb9_smoke_n8.py` — mid-file импорт `prism.model.dose` остаётся mid-file (строки ~190-193 с комментариями r1/r2).
4. **`prism/__init__.py`.** (а) все значения `_LAZY` вида `"pkg.mod"` (77 записей;
   проверить: `python3 -c "import ast; ..."` или grep, что значений без точки нет);
   (б) fallback `__getattr__` пробует `""`, `core.`, `model.`, `infra.`;
   (в) руками: `.venv/bin/python -c "import sys, prism; print('torch' in sys.modules); from prism import compute_esg, lopo_direction, artifact_io; print(compute_esg.__module__, lopo_direction.__module__, artifact_io.__name__)"`
   (ожидание: False / prism.model.esg / prism.core.lopo / prism.infra.artifact_io).
5. **Три __file__-глубины** (файл теперь на уровень глубже — корень репо ищут по
   маркеру pyproject.toml): `prism/model/backend.py` (_pslib), `prism/model/calibration.py`
   (_default_pin_dir), `prism/model/exp38_hi_common.py` (REPO). Проверить, что цикл
   сходится в корень репо (pyproject.toml на уровне /home/survivor/work/prism), и что
   при Kaggle-flattening (нет __file__) поведение не хуже прежнего (calibration:
   NameError → None сохранён).
6. **Kaggle-механика** (`kaggle_kernel/build_kernel.py`): (а) `prism_mods` список =
   `prism.model.jacobian/bridge/esg/calibration` + `prism.infra.cache_io/layer_selection`;
   (б) `strip_prism_imports` режет строки `from prism.` ЛЮБОЙ глубины (проверить на
   строке `from prism.model.jacobian import X`); (в) same-package относительные
   импорты внутри prism/ (`from .jacobian import bridge_objective` в
   `prism/model/bridge.py` ~строка 152) — strip_local_imports их режет при инлайне;
   (г) `python3 -m pytest tests/test_kernel_calib_pins.py -q` = passed
   (guard assert_no_bare_prism жив).
7. **Конвенция внутри prism/**: same-package = относительные, cross-package =
   абсолютные. Единственный ожидаемый cross-package абсолютный импорт:
   `prism/infra/pipeline.py`: `from prism.model.interventions import EditSpec`.
   Иные `from prism.<pkg>.<mod> import` ВНУТРИ prism/ (кроме self-импорта
   prism/core/tag.py:24) = находка.
8. **Отсутствие шимов**: в `prism/` на старом уровне нет ни одного `<mod>.py`
   (п.2), и `from prism import <mod>`-fallback не маскирует отсутствие переезда —
   т.е. `prism/core/__init__.py`, `prism/model/__init__.py`, `prism/infra/__init__.py`
   существуют и ПУСТЫ (это пакетные init, не шимы; проверить размеры).

## Формат результата (единый файл)
Файл: `/home/survivor/work/prism/docs/dynamic/PRISM_PKG_REFACTOR_REVIEW_R1.md`
СОЗДАЙ ЕГО ПЕРВЫМ ЖЕ ВЫЗОВОМ ИНСТРУМЕНТОВ с заголовком и `VERDICT: REVISE`
(заглушка; финальный вердикт впишешь в конец работы — файл обязан кончаться строкой
`VERDICT: PASS|REVISE|FAIL` и маркером `REVIEW_PKG_REFACTOR_R1_DONE`).
Структура: `## Вердикт`, `## Находки` (MAJOR/MINOR/NIT, каждая с файлом:строкой и
командой-воспроизводителем), `## Проверенные задания` (1-8: выполнено/результат одной
строкой), `## Итог`.

## Бюджет
- Чтений файлов: ≤ 25 (git diff/grep/ls/pytest-команды не в счёт).
- pytest полный НЕ запускать (итог исполнителя приведён выше); можно
  `tests/test_kernel_calib_pins.py` и `tests/test_prism_lazy_init.py` (быстрые).
- Время: ≤ 25 минут. Если задание не выполнимо — так и напиши, не тяни.

## Маркер (обязательно последней строкой файла результата)
REVIEW_PKG_REFACTOR_R1_DONE
