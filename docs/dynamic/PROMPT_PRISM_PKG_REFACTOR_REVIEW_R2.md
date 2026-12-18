# PROMPT: PRISM_PKG рефакторинг — ревью R2 (узкое: fix-wave) (headless, obleth/ngenix-llm:off)

Ты — ревьюер второго раунда. R1 (docs/dynamic/PRISM_PKG_REFACTOR_REVIEW_R1.md)
вернул REVISE с MAJOR-1/MAJOR-2 + MINOR-1/2 + NIT-1/2. Исполнитель применил
фиксы. Твоя задача — ТОЛЬКО верифицировать fix-wave. Ядро переезда R1 уже
подтвердило — не пересматривай.

## ШАГ 0 (первым действием)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_PRISM_PKG_REFACTOR_REVIEW_R2.md`

## Факты
- Fix-wave = последний слой изменений в рабочем дереве: 17 file-pinned spec-лоадов
  (AT2/AT8/AT11-семейства + experiments/_test_calib_pin.py) + tools/g8_gate.py
  (2 строки: metadata "module" + sha256_file-путь) + prism/model/diagnostics.py
  (same-package импорты absolute → relative) + prism/__init__.py (docstring +
  комментарий) + AGENTS.md (1 строка пути).
- Известный ФОН: `python tools/g8_gate.py` после построения meta падает на
  `GOLDEN_FAIL` (дрейф 3 SB8-документов против золотого артефакта
  results/E16s/sb8_alpha_report.json) — **предсуществующий**, в fix-wave не
  входит; НЕ зачитывать как находку. Критерий для g8_gate.py: meta-блок
  (script_sha/module_sha) СБРАЛСЯ без FileNotFoundError.
- Полный pytest после фиксов = 429 passed / 10 skipped (перепроверять целиком
  НЕ надо).

## Задания
1. R1-репродуктор MAJOR-2 теперь чистый:
   `cd /home/survivor/work/prism && grep -rnE '"prism"\s*,\s*"(explog|nulls_and_stats|field|calibration|json_utils)\.py"' experiments tools --include="*.py"`
   → 0 хитов. Каждый из 13 файлов fix-wave: путь в spec-лоаде существует
   (`test -f` на целевые 5 модулей: prism/infra/explog.py, prism/core/
   nulls_and_stats.py, prism/core/field.py, prism/model/calibration.py,
   prism/infra/json_utils.py).
2. `tools/g8_gate.py:104-105`: строки содержат `prism/infra/docs_number_gate.py`
   (и metadata, и sha256_file); файл существует. (Запускать гейт целиком НЕ надо —
   GOLDEN_FAIL фон.)
3. `prism/model/diagnostics.py`: same-package импорты теперь относительные
   (`from .bridge import ...` и т.п.); `grep -n "from prism.model." prism/model/
   diagnostics.py` = пусто; `.venv/bin/python -c "import prism.model.diagnostics"`
   проходит.
4. `prism/__init__.py` docstring + комментарий: текст соответствует реальности
   (шимов нет, 77 имён, пути в подпакетах). Противоречий с кодом в том же файле
   нет.
5. AGENTS.md: строка диспетчера ссылается на `prism/model/backend.py`.
6. Fix-wave не тронул ничего вне перечисленных 6+13 файлов:
   `git diff --stat` сравнить со списком (учти: в рабочем дереве ЕСТЬ и
   рефакторинг R1 — сравнивай по логике «каждое изменение в fix-wave-файлах
   = либо R1-подстановка путей, либо fix-wave-правка»).
7. (быстрые тесты) `.venv/bin/python -m pytest tests/test_kernel_calib_pins.py
   tests/test_prism_lazy_init.py -q` = passed.

## Формат результата
Файл: `/home/survivor/work/prism/docs/dynamic/PRISM_PKG_REFACTOR_REVIEW_R2.md`
СОЗДАЙ ЕГО ПЕРВЫМ ЖЕ ВЫЗОВОМ ИНСТРУМЕНТОВ (заголовок + `VERDICT: REVISE`-заглушка).
В финальной версии файл обязан кончаться строкой `VERDICT: PASS|REVISE|FAIL`
(одна) и маркером `REVIEW_PKG_REFACTOR_REVIEW_R2_DONE` — маркер дописывать
ТОЛЬКО когда работа завершена (в R1 маркер был в заглушке — не повторяй эту
ошибку: в заглушке пиши «(маркер впишу в конец работы)» без самого маркера).
Структура: `## Вердикт`, `## Находки` (если есть), `## Задания` (1-7, по строке
каждое), `## Итог`.

## Бюджет
Чтений файлов ≤ 10. Время ≤ 12 минут.
