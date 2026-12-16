# CORE1 R1 — отчёт (часть 1: `dump_json_atomic` в ядро)

STATUS: done (часть 1; части 2–3 не начаты)
Дата: 16.12 (по решению оператора исполняется только часть 1).

## 1. Эталон ДО/ПОСЛЕ (байты)

Эталон: фикс. объект (вложенный dict, unicode, `np.float64`), вызов текущей функции,
байты + sha256 + текст исключения записаны в `/tmp/core1_ref.txt` ДО правки;
после переноса тот же скрипт через `prism.artifact_io` → `/tmp/core1_ref_after.txt`.

| Кейс | ДО (tools/artifact_io.py) | ПОСЛЕ (prism/artifact_io.py) | Совпадение |
|---|---|---|---|
| good-объект | sha256 03221d130e4c…c59c69 | идентично | байты побитово |
| NaN/Inf | `ValueError: Out of range float values are not JSON compliant: nan`, target не создан, tmp-остатков нет | идентично | текст исключения + поведение |
| `np.int64` | `TypeError: Object of type int64 is not JSON serializable` (поведение сохранено) | идентично | текст исключения |

`diff /tmp/core1_ref.txt /tmp/core1_ref_after.txt` → **пусто** (0 строк).

## 2. API-дифф

- `dump_json_atomic(obj, path, indent=1)` — сигнатура и поведение без изменений (реализация
  перенесена дословно; `allow_nan=False`, tmp + `os.replace`, `ensure_ascii=False`).
- `prism/artifact_io.py` — новая реализация (pure: json+os, в лёгкий бандл).
- `tools/artifact_io.py` — тонкий shim: re-export из `prism.artifact_io` + `__all__`,
  без дублирования логики; корень репозитория подставляется в sys.path (у части
  скриптов в пути только `tools/` — иначе `from artifact_io import …` ломалось бы).
- Импортеры (96 `from tools.artifact_io import …` + 78 `from artifact_io import …`) не тронуты;
  все импортируют только `dump_json_atomic` (проверено grep по всему репо).
- Смоук обоих стилей из каталога `experiments/_audit_checks/` (условие at2e_r65_selfcheck.py:
  в sys.path только tools/ и experiments/at2): `BOTH_STYLES_OK`, оба импорта дают один объект.
- `generate_null` и статистика нулей — НЕ тронуты (часть 2).

## 3. Тест

`tests/test_artifact_io_parity.py` (рядом с тестами ядра в `tests/`): 4 теста.

| Тест | Что ловит | Результат |
|---|---|---|
| `test_shim_is_reexport` | дублирование логики в shim (obj identity) | passed |
| `test_parity_bytes_identical` | расхождение байтов между стилями импорта | passed |
| `test_nan_raises_and_target_untouched` | тихий NaN, оборванный target, tmp-мусор | passed |
| `test_mutation_pair_allow_nan_true_does_not_raise` | мутационная пара: `allow_nan=True` НЕ падает ⇒ NaN-тест чувствителен к флагу | passed |

Прогон: `.venv/bin/python -m pytest tests/test_artifact_io_parity.py -q` → **4 passed** (7.14 s).

## 4. Кейсы known-answer / прогон реестра

Не начаты: кейсы K1–K5 (`prism/invariants.py`) и прогон `run_invariants` — часть 2,
решение оператора: сегодня только часть 1. API-дифф `generate_null` — см. раздел 2 (пустой).

## 5. ЧТО ОСТАЛОСЬ НЕПРОВЕРЕННЫМ

1. `import prism.artifact_io` вызывает `prism/__init__.py` (тяжёлый: torch/datasets) —
   для 96 импортеров `from tools.artifact_io import …` это новый тяжёлый транзитивный
   импорт; в venv проверено, что работает, в окружении без torch/datasets не проверялось.
2. `tools/gate_all.sh` → rc=1: G7-долг (P3_TK_SHA_NOT_RECONSTRUCTIBLE / P3_TK_DUP_SHA на
   trackio-записях прошлых эпох, 156+82 предсуществующих failure) — ни одна ошибка не
   ссылается на файлы части 1; причинно от моих правок не зависит (артефактов не пишу).
3. 174 импортера не пере-прогонялись целиком — проверены только оба стиля импорта +
   grep, что импортируется единственный символ `dump_json_atomic`.
4. Поведение при `indent=None`/других indent и на очень больших объектах — эталон покрывает
   только `indent=1` (реальный режим вызовов).

## 6. ЧАСТИ 2–3 НЕ НАЧАТЫ

Часть 2 (`seed_schedule` в `generate_null`, кейсы K1–K5, spearman cross-check,
FIX_PROPAGATION) и часть 3 не начаты по решению оператора (сегодня только часть 1).

CORE1_DONE
