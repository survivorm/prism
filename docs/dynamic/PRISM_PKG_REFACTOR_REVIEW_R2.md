# PRISM_PKG рефакторинг — ревью R2 (узкое: fix-wave)

R1 (`docs/dynamic/PRISM_PKG_REFACTOR_REVIEW_R1.md`, VERDICT: REVISE,
MAJOR-1/MAJOR-2 + MINOR-1/2 + NIT-1/2) → исполнитель применил фиксы.
R2 проверяет ТОЛЬКО fix-wave; ядро переезда не пересматривается (подтверждено R1).

## Вердикт

**PASS (fix-wave).** Все 6 замечаний R1 закрыты корректно, без побочных
правок вне заявленного состава. Зафиксирована 1 не-блокирующая находка
F-R2-1: тот же класс дефекта (file-pinned spec-лоады по старым плоским
путям) уцелел в 5 AT0/AT3-файлах, которые **не входили** в список R1
MAJOR-2 и в fix-wave не включались — к fix-wave претензий не даёт,
требует отдельной follow-up волны.

## Находки

### F-R2-1 (MINOR, не-блокирующая, OUT-OF-SCOPE fix-wave): остаточные
старые плоские пути в AT0/AT3-семействе

R1-регулярка MAJOR-2 ловила только форму `os.path.join(ROOT, "prism", "<mod>.py")`
(два аргумента). Форму `"prism/<mod>.py"` **одной строкой** она не ловит, и в
этом виде дефект уцелел (файлы-цели больше не существуют — в старом уровне
`prism/` только `__init__.py`; `ls prism/*.py` подтверждено). Ни R1, ни
fix-wave эти строки не правили (diff этих файлов пуст — сверено
`git diff <файл>` = пусто):

| Файл:строки | Что | Состояние |
|---|---|---|
| `experiments/AT3.py:83-85` | `_sl(..., os.path.join(ROOT, "prism/explog.py"))`, `"prism/nulls_and_stats.py"`, `"prism/field.py"` | упадёт в runtime на `spec.loader.exec_module` |
| `experiments/at0/at0_7_core.py:33-34` | `_load_p("prism_explog", "explog.py")` — база `_load_p` = `os.path.join(_ROOT, "prism", rel)` (определение на :26-31) → `prism/explog.py`, `prism/nulls_and_stats.py` | то же |
| `experiments/AT0_2b_ra_split.py:65,401` | `os.path.join(ROOT, "prism/field.py")` + `sha256_file(...)` пин | то же |
| `experiments/at0/at0_1_r6_annotation.py:13` | `spec_from_file_location("pf", os.path.join(ROOT, "prism/field.py"))` | то же |
| `experiments/at0/AT0_7_loop.py:322` | `sha256_file(os.path.join(ROOT, "prism/field.py"))` | `FileNotFoundError` в runtime |

Квалификация: те же исторические AT-скрипты, тот же класс, что MAJOR-2; по
репо-культуре воспроизводимости («скрипты обязаны пере-запускаться», аргумент
R1) заслуживают починки, но это расширение области, а не дефект fix-wave.
Рекомендация: follow-up волна с паттерном
`grep -rnE '"prism/(explog|nulls_and_stats|field|calibration|json_utils)\.py"' experiments tools --include="*.py"`.

## Задания

1. **PASS.** `grep -rnE '"prism"\s*,\s*"(explog|nulls_and_stats|field|calibration|json_utils)\.py"' experiments tools --include="*.py"` = 0 хитов (grep exit 1). Все 5 целевых модулей существуют: `test -f` OK на `prism/infra/explog.py`, `prism/core/nulls_and_stats.py`, `prism/core/field.py`, `prism/model/calibration.py`, `prism/infra/json_utils.py`. Все 16 файлов из таблицы R1 MAJOR-2 (at8 ×7, at2 ×5, at11 ×3, `_test_calib_pin.py`) имеют чисто подстановочный diff (проверено `git diff` по каждому: только смена пути, ничего другого).
2. **PASS.** `tools/g8_gate.py:104-105`: `"module": "prism/infra/docs_number_gate.py"` и `"module_sha": sha256_file(REPO / "prism" / "infra" / "docs_number_gate.py")`; файл существует; `from prism.infra import docs_number_gate` импортируется (`gate import OK`) ⇒ meta-блок собирается без FileNotFoundError. Гейт целиком не запускался (GOLDEN_FAIL-фон по условию не зачитывается).
3. **PASS.** `prism/model/diagnostics.py:11-16` = `from .bridge import jacobian_gap`, `from .calibration import (...)`, `from .jacobian import compute_jacobian_for_tokens`; `grep -n "from prism.model." prism/model/diagnostics.py` = пусто; `.venv/bin/python -c "import prism.model.diagnostics"` проходит (`import OK`).
4. **PASS.** Docstring `prism/__init__.py`: ложное обещание backward-compatibility снято, вместо него честно написано «шимов по старым путям НЕТ (решение оператора)», указаны работающие формы (`prism.model.jacobian` + `from prism import jacobian` через fallback) — совпадает с кодом (`__getattr__` пробует префиксы `""/"core."/"model."/"infra."`). «77 имён (73 + 4 LOPO)» — подтверждено: `len(prism._LAZY)` = 77, дублей нет; все 77 значений-путей существуют на диске (`missing: NONE`). «Шимов нет» — подтверждено: в старом уровне `prism/` только `__init__.py`. Противоречий docstring/комментариев с кодом в том же файле нет.
5. **PASS.** `AGENTS.md:53` (diff: `prism/backend.py` → `prism/model/backend.py`): строка диспетчера ссылается на `prism/model/backend.py`; `prism/model/backend.py` существует (входит в diff рефакторинга).
6. **PASS.** `git diff --stat`: 198 файлов = R1-переезд (ренеймы `prism/*` → подпакеты + массовая подстановка путей, R1 подтвердил) + fix-wave. Каждое изменение в fix-wave-файлах (`tools/g8_gate.py` — импорт + 2 строки meta; `prism/model/diagnostics.py` — 3 импорта; `prism/__init__.py` — таблица `_LAZY` (пути) + docstring + комментарий + fallback на 3 уровня; `AGENTS.md` — 1 строка; `experiments/_test_calib_pin.py` — импорт + строка пути `prism/model/calibration.py`; 16 spec-load-файлов — только пути) = либо R1-подстановка пути, либо заявленная fix-wave-правка. Чужих правок в fix-wave-файлах не обнаружено. Файлы, затронутые только R1 (180+), в пересмотр не входят.
7. **PASS.** `.venv/bin/python -m pytest tests/test_kernel_calib_pins.py tests/test_prism_lazy_init.py -q` → `6 passed in 34.94s`.

## Итог

Fix-wave применён полностью и без отклонений: MAJOR-2 (spec-лоады) закрыт по
всему списку R1, MINOR-1 (docstring) и MINOR-2 (относительные импорты) закрыты
по существу, NIT-1 (путь в AGENTS.md) и NIT-2 (комментарий «77 имён, пути в
подпакетах») закрыты. Быстрые тесты зелёные, `g8_gate.py` meta-блок собирается.
Вердикт по fix-wave: **PASS**. Единственная находка F-R2-1 (остаточные
старые пути в AT0/AT3-семействе, 5 файлов) не относится к fix-wave и не
блокирует приёмку; рекомендована отдельная follow-up волна с расширенной
регуляркой (форма одной строки `"prism/<mod>.py"`).

VERDICT: PASS
REVIEW_PKG_REFACTOR_REVIEW_R2_DONE
