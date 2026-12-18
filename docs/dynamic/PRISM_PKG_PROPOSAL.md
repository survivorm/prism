# PRISM_PKG_PROPOSAL — пакетная структура `prism/` + инвентарь дубликатов (ЧЕРНОВИК, 18.12)

Запрос оператора: «продумай структуру приведения ./prism/ в нормальную пакетную, а не
плоское нечто» + «посмотри на предмет дубликатов, внимательно». Документ — предложение
для обсуждения, НЕ реализация. Числа — извлечённые (ссылка `файл:строка` в тексте).

## 1. Текущее состояние (факты)

- **39 файлов, 9648 строк** (`wc -l prism/*.py`, 18.12): 37 трекаемых + 2 новых
  модуля T4.1-2 (`masplit.py` 91 стр., `surrogates.py` 127 стр.) — ещё untracked,
- **Публичный API** = ленивая таблица `_LAZY` в `prism/__init__.py`: 73 имени → 15+
  модулей (PEP 562 `__getattr__`; `import prism` тянет ноль подмодулей — решение
  16.12, цена eager-импорта была 5.01 с / 4409 модулей).
- **185 файлов** в `experiments/ tools/ tests/` импортируют `prism.*` напрямую
  (`grep -rlE "^from prism|^import prism|from prism\."` , 18.12) — мимо `__init__`,
  т.е. физический переезд модуля ломает каждый такой импорт без шима.
- **Байт-стабильность**: на байты сериализации опираются опубликованные артефакты
  и канонические имена store (AT0: `results/AT0/store/<sha16>.json`, где имя = sha256
  первых 16 символов `json.dumps(jclean(store), sort_keys=True)` —
  `experiments/at0/AT0_7_loop.py:240`).
- **Корень репо** — `pyproject.toml` в корне (маркер для `__file__`-поиска).
- **Kaggle-flattening** (`kaggle_kernel/build_kernel.py`): все модули prism
  инлайнятся в ОДИН файл (`os.walk` рекурсивно, строка 215-219), строки
  `from prism.X import` И относительные `from .X import` вырезаются (строки 47-110).
  ⇒ Глубина пакета для flattening-ядра прозрачна.

## 2. Инвентарь дубликатов (проверено по исходникам, 18.12)

### 2.1 Истинные контентные дубли (одна и та же математика)

| # | Что | Где | Вывод |
|---|---|---|---|
| Д1 | `isotropic_reference` ×2 | `p_algebra.py:75` (`‖P(p)‖²_F/K` = `trace_P2(p)/K`) и `operator_checks.py:58` (`‖O‖²_F/dim_in` для квадратного O) | **p_algebra-версия — частный случай** operator_checks-версии при O = P_matrix(p). НО формулы дают различие в последнем ULP (порядок сложения `trace_P2(p)` vs `(P**2).sum()`), а на значения опираются опубликованные числа ⇒ **НЕ объединять**; сделать cross-ref в docstring (дёшево, без изменения байт). |
| Д2 | `_n_layers` ×2 | `interventions.py:752` и `jacobian.py:734` | Приватные, одинаковая семантика (fallback на `text_config` отличается в одной детали: `getattr(cfg,"text_config",cfg)` vs `hasattr`-ветка). Объединение = тривиально, но оба torch-модуля с опубликованными артефактами; риск ≈ 0, награда ≈ 0 ⇒ **оставить**, пометить в карте. |
| Д3 | `get_layer_types` ×2 | `calibration.py:71` и `layer_selection.py:28` | **Осознанный дубликат**: `layer_selection` — standalone-копия для Kaggle-inlining (docstring строка 20-24: «Inlined copy … so this module stays standalone for kernel inlining»). Не чинить без переделки inline-механики. |

### 2.2 «Дубликаты» — три байт-контракта JSON (НЕ объединять)

Четыре писателя, **взаимопротиворечащие семантики NaN**, все несущие:

| Писатель | NaN → | Кто несёт контракт |
|---|---|---|
| `artifact_io.dump_json_atomic` (`artifact_io.py:20`) | **ValueError** (fail-loud) | опубликованные артефакты; «поведение байт-в-байт прежнее — на эти байты опираются опубликованные артефакты» (docstring) |
| `field.jclean` (`field.py:161`) | **None** (тихо!) | **store-именование серии AT0** (`AT0_7_loop.py:240`, активно в AT0_2b r3: `AT0_2b_ra_split.py:590,595,720`) |
| `json_utils.sanitize`+`dump` (`json_utils.py:44,83`) | строка **`"nan"`** | exp38-серия (10 файлов, `experiments/e31_40/*`) |
| `cache._json_dump_value` (`cache.py:244`) | строка `"nan"` (с обратным `_json_load_value`) | round-trip `MetricCache` |

**Вывод**: это не дубликаты, а три разных байт-контракта под три семейства артефактов.
Объединение семантик = сдвиг байт = поломка канонических имён store / несовпадение
опубликованных артефактов. Единственное оправданное действие: **один канонический
путь на семейство** (артефакт → `dump_json_atomic`; store/claim → `jclean`+`sort_keys`;
экспериментный output → `json_utils.dump`) + cross-ref в docstring'ах. Это
документация, не рефакторинг.

### 2.3 Известный долг (зафиксирован в `prism/review.md` §Б п.1, не новый)

- Bootstrap ×3 с разными конвенциями: `cache.bootstrap_ci` (одна выборка),
  `cache.bootstrap_ci_paired` (paired медианы-разности),
  `nulls_and_stats.paired_bootstrap` (ресемплинг ДОКУМЕНТОВ, stat_fn).
  + 13 экспериментальных файлов с рукописным бутстрапом (замер review.md 17.12).
- `gauge_share` ×2 (`p_algebra.py:104` Gramian-numpy vs `spectral.py:326`
  spectrum+eigenvectors-torch) — **задокументировано как НЕ-дубликат** (разные входы;
  docstring `p_algebra.py:104-113` явно говорит «Not a duplicate»).
- Строковая нормировка в `field.py` — 5 мест (строки 36/42/47 с clamp `1e-12`,
  строки 204/211 БЕЗ clamp). Места 204/211 работают на гарантированно ненулевых
  входах; трогать канонический оценщик AT-серии (гейт G1′) ради эстетики — не стоит.

### 2.4 Итог по дубликатам

Новых «тихих» дублей (одна формула под двумя именами без докстринг-пометки) — **не
найдено**: все 4 совпадения имён на топ-уровне либо задокументированы (Д3, gauge_share),
либо частные случаи с ULP-риски (Д1), либо тривиальные приватные (Д2). Реальный
проблема плоскости — не дубликаты, а **уровневая мешанина** (§3).

## 3. Целевая структура (предложение)

### 3.1 Принципы
1. **Ноль правок на 185 вызывающих** — переезд через one-line shim-модули
   (`prism/field.py` → `from prism.core.field import *`). Все существующие импорты
   (`from prism.field import jclean`) продолжают работать; grep-гейты
   (`tools/gate_core_import.py`) и счётчики review.md §А не меняют паттерны.
2. **Байт-контракты не трогаются** (п.2.2).
3. **Лёгкий бандл** (Kaggle-light, без torch) = только `core/` — это уже де-факто
   существующее деление по зависимостям (замер импортов, 18.12: pure = 21 модуль,
   torch = 12, transformers/datasets/matplotlib = 3).

### 3.2 Схема

```
prism/
  __init__.py          # ленивая таблица _LAZY: 73 имени → НОВЫЕ пути (API не меняется)
  core/                # ЛЁГКИЙ БАНДЛ: чистая математика (numpy/scipy, без torch)
    field.py  p_algebra.py  operator_checks.py  cheap_invariants.py
    behavior.py  nulls_and_stats.py  permutation.py  tag.py
    svd_bundle.py  kinetic.py  topology.py  transport.py
    profiles.py  invariants.py  lopo.py
    masplit.py (НОВЫЙ, T4.1-2)  surrogates.py (НОВЫЙ, T4.1-2)
  model/               # TOРCH-слой (зависит от модели/веса)
    jacobian.py  calibration.py  esg.py  spectral.py  bridge.py
    dose.py  interventions.py  jstruct.py  holonomy.py  noise.py
    backend.py  exp38_hi_common.py  diagnostics.py
  infra/               # ПЛUMBING: IO / лог / кэш / пайплайн
    explog.py  json_utils.py  artifact_io.py
    cache.py  cache_io.py  pipeline.py  layer_selection.py
    docs_number_gate.py
  # --- 34 shim-модуля по старым путям (по строке):
  prism/field.py          -> from prism.core.field import *      # noqa
  prism/p_algebra.py      -> from prism.core.p_algebra import *  # noqa
  ... и т.д.
```

Раскладка по зависимостям (замер 18.12, `ext:` = тяжёлые импорты):
- **core/** (20): все `ext: pure` + `transport.py` (scipy) + `invariants.py`
  (scipy lazy). Проверено: ни один core-модуль не импортирует torch-модуль.
- **model/** (13): все с `torch` (калибрация + jacobian — также transformers;
  diagnostics — ещё matplotlib).
- **infra/** (8): `cache.py` (torch, но это plumbing — кэш целей, а не математика
  модели; можно переставить в model/ — открытый вопрос к ревью).

### 3.3 Рiscos переезда (проверено)

| Риск | Статус |
|---|---|
| `__file__`-глубина: `backend.py:67` `parents[1]`, `calibration.py:45-46` `here.parent.parent`, `exp38_hi_common.py:45` `dirname(__file__)/..` — три места считают корень репо от ГЛУБИНЫ файла | **Реальный**: переезд на уровень глубже сломает все три. Фикс: поиск маркера `pyproject.toml` вверх (3 функции-вспомогателя, ~10 строк). `docs_number_gate.py` безопасен (`root` — параметр, строки 52-54). |
| `calibration.py:39-54` `__file__`-fallback для Kaggle-flattening | Уже обрабатывает отсутствие `__file__`, НО строит путь от глубины (`here.parent.parent`, строка 45-46) — входит в три места выше. |
| build_kernel flattening | **Прозрачен**: `os.walk` рекурсивный + strip обоих видов импортов (§1). Новые `__init__.py` в подпакетах инлайнятся как пустые модули (текущий `prism/__init__.py` уже инлайнится). |
| Ловушка имён `prism/field.py`-шим vs `prism/core/field.py` | Нет конфликта (разные пути); `from prism.field import X` резолвится в шим → `*`-экспорт. |
| Байт-артефакты | Не трогаются (§2.2). |
| `tools/gate_core_import.py` fixtures (raw-совпадения) | Проверить при реализации; паттерны `prism.<mod>` на стороне вызывающих не меняются. |

### 3.4 Стоимость и порядок (если утвердить)

1. **Коммит 1** (механика, без логики): `git mv` 34 модуля + 34 shim'а +
   `_LAZY`-таблица + 3 фикса `__file__`-глубины (backend/calibration/exp38_hi_common)
   + строки review.md §А. Проверка: полный
   `tests/` (он существует и закрывает модули) + `run_invariants(0)` + mixed-script
   скан. Ожидание: 1-2 ч работы + ревью.
2. **Коммит 2 (опционально, позже)**: миграция 185 вызывающих на новые пути +
   удаление шимов. Не срочно — шим по строке не гниёт.
3. **НЕ делать** (ponytail-границы): объединение JSON-семантик (байты!),
   объединение `isotropic_reference` (ULP!), переименование `gauge_share`
   (73-имённый API), перенос `field.py`-контрактов (G1′-оценщик AT-серии).

### 3.5 Альтернатива «ничего не двигать»
`prism/review.md` §А уже работает как де-факто карта (правило «файл обязан
прочитаться до написания новой функции»). Если переезд не утверждён, единственный
обязательный фикс из этого дока = cross-ref в docstring'ах Д1/Д2 (10 минут).

## 4. Открытые вопросы к ревью/оператору
1. `cache.py` в `infra/` или `model/` (torch-зависимость vs plumbing-роль)?
2. Шимы — на всегда (1 строка) или план миграции 185 вызывающих в волне X?
3. Новые модули T4.1-2 (`masplit.py`, `surrogates.py`) — рождаются сразу в
   `core/` (если переезд утверждён ДО их коммита) или по старому пути + шим?
   (Субагент-имплементатор T4.1-2 уже пишет их в плоский `prism/` — см.
   PROMPT_T41_2_IMPLEMENT_R1.md; перенос будет в коммите-1 механики, если утвердим.)
