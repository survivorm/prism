# Ревью ТЗ STRAYED C5 (R2, верификационный) — 10 минут

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
**Время-бокс: 10 минут.** R1-ревью (`docs/dynamic/TZ_STRAYED_C5_REVIEW.md`) дало
REVISE (2 MAJOR + 4 MINOR + 3 NIT). TZ обновлён до v1.1. Твоя задача — ТОЛЬКО
сверить, что правки применены (не переревьюировать методологию — R1 её проверил).

## Файлы
- TZ v1.1: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C5.md (sha256 в шапку)
- R1-ревью: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C5_REVIEW.md
- Код (для MAJOR-2): /home/survivor/work/prism/prism/calibration.py (строки 21–23, 155–165)
- Скрипт (для MAJOR-1/2): /home/survivor/work/prism/experiments/_audit_checks/c5_exp11a_rank.py
- Пин (для MINOR-1): /home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json

## Чек-лист (таблица: № | фикс | статус | что нашёл)
1. MAJOR-1: имя артефакта `results/exp11a_rank_recalc.json` в TZ §4 И в скрипте
   (OUT_ARTIFACT) — совпадает с runbook (`docs/dynamic/STRAYED_RUNBOOK.md` блок C5).
2. MAJOR-2: TZ использует `PRISM_CALIB_REQUIRE_PIN` (не `PRISM_CALIB_PIN_REQUIRE`)
   во всех местах; скрипт выставляет ту же переменную; calibration.py читает её
   (строки 23, 160).
3. MINOR-1: TZ фиксирует что пин уже сгенерирован (2026-11-28, fp 0e5ad41d648c83bd),
   инструкция «закоммитить, не перегенерировать»; пин существует на диске
   (ls -la, размер ~3.8 КБ).
4. MINOR-2: TZ публикует ОБА счётчика (строго 324/324; |Δ|>1e-6 = 171).
5. MINOR-3: в TZ зафиксировано ВОЗРАЖЕНИЕ (системный python3 имеет trackio 0.45.1;
   C4-r2-лог доказательство) — проверка: `python3 -c "import trackio"` на этой
   машине работает? (1 команда)
6. MINOR-4: память в TZ ~4–5 GB.
7. NIT-1: TZ пишет `sorted(topk-32(...))`.
8. v1.1-заголовок в TZ есть; CJK-clean (grep диапазона \u3000-\u9fff).

## Критерии
MAJOR = фикс не применён. MINOR = частичное применение. NIT = косметика.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C5_REVIEW_R2.md
(ПЕРЕЗАПИСАТЬ, если есть; шапка: sha256 TZ v1.1, дата, «R2»). Таблица 1..8.
«VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: TZ_C5_REVIEW_R2_DONE
