# PROMPT: AT8_7 — ревью R2 (верификация фиксов по R1)

Ты — внешний ревьюер (read-only). Это раунд 2: проверяй, что 4 пункта R1
закрыты ПРАВИЛЬНО, и что исправления ничего не сломали. Пишешь ОДИН файл:
`docs/dynamic/AT8_7_main_REVIEW_R2.md`. Структура: по пунктам — где/что/
почему/серьёзность. Финал: `VERDICT: PASS|REVISE|FAIL`, затем ровно
`AT8_7_MAIN_REVIEW_R2_DONE`. Бюджет ≤ 12 вызовов. Чужие файлы не трогать
(scratch — только /tmp).

## Ввод (контекст)
- R1: `docs/dynamic/AT8_7_main_REVIEW_R1.md` (REVISE: M3 major — power; M1 —
  гейт `ans ∉ фраза`; M2 — C1-assert «промежуточные»; minor — script_sha
  placeholder; 2 note). Ответка: `docs/dynamic/AT8_7_main_REVIEW_R1_answers.md`
  (читать — там позиции: M1 закрыт документацией избыточности, M2 оспорен с
  замером, M3 исправлен, minor-sha — root-причина + фикс).
- Коммит раунда: `315657a` (12 файлов). Артефакты:
  `results/AT8/AT8_7_main.json` (стор, НЕ перепускался),
  `results/AT8/AT8_7_main_verdict.json` (r1a),
  `results/AT8/AT8_7_main_verdict_r1.json` (старый, сохранён),
  `experiments/at8/AT8_7_analyze.py`, `experiments/at8/AT8_7_main.py`,
  `kaggle_kernel/build_kernel.py`.
- TZ: `docs/TZ_AT8_7.md` (§0, §2, §5 — для проверки power-определения и
  C1-assert'а).

## Проверки (по порядку)

1. **M3 (power) — главная.** (a) power-блок в AT8_7_analyze.py: механизм —
   ресэмплинг task-пар с повтором (B=2000, seed=0), в каждом ресэмпле тот же
   permutation-тест (B=2000, seed=1) и тот же bootstrap CI (B=2000, seed=0),
   что гейты TZ §5; power = доля прохождения. (b) Верифицируй НУЖНО
   ли число: пересчитай power_perm_C1_C5 скриптом в /tmp (механизм: как в
   анализаторе; допуск ±0.02 — Monte-Carlo-шум). (c) Честность чтения:
   power_joint = 0.6605 — ограничен ли он базой q0 (σ_d=0.305 > Δ=0.1618);
   не приукрашено ли (MDE80 опубликован?). (d) store_sha256 r1a == r1
   (стор не тронут).
2. **M2 (C1-guard).** (a) Guard в build_phrases: `assert not ((inter − tnums)
   & nums_in(c1))` — где inter = все значения подопераций дерева gold_expr.
   (b) Прогони build_phrases по ВСЕМ 64 задачам банка (bank_of(64), без
   модели) — 0 срабатываний. (c) Негативный кейс: фраза с промежуточным, не
   являющимся числом задачи (например 3*7+2, «to get 21» при числах {2,3,7})
   — guard ловит. (d) Ответка: замер i=52 (фразы, CI без i=52) — сверь
   цифры ответки со стором (n=16, CI15 [0.156;0.375], CI10 [0.039;0.328],
   p=0.0005).
3. **M1 (документация).** Ответка аргументирует: индукция TZ §0 (gold ∉ фраза
   ⟹ ans ∉ числам фразы); C7 — копия и есть механизм; стор без per-gen
   данных (проверь структуру стора: conds — только flip_correct/flip_any/n).
   TZ не изменён (git diff 315657a -- docs/TZ_AT8_7.md пуст), в код мёртвой
   проверки нет. Оспаривай, если аргумент слаб.
4. **Minor-sha (cell-order).** (a) build_kernel.py: env-строка теперь в
   НАЧАЛЕ script-клетки (до модульного кода) — проверь порядок строк;
   runner-строка осталась (маркер). (b) verdict r1a: main_script_sha256 =
   5a4c5e44… == `git show 17619fe:experiments/at8/AT8_7_main.py | sha256sum`
   (перепроверь); assert в analyze() на это есть. (c) machine-поля: `machine`
   (данные) vs `analyze_machine` (r1a) — неоднозначность r1 (per `**res`)
   снята.
5. **Регрессии.** (a) `git diff 315657a^..315657a --stat` — только 12 файлов
   раунда, чужих (E16S и пр.) нет. (b) Вердикт r1a == ANSWER_YES, все гейты
   как в r1 (CI [0.1324;0.3603]/[0.0221;0.3088], perm 0.0025, m=17, frac=1.0)
   — цифры r1 не изменились. (c) ruff на 3 изменённых скриптах — green.
   (d) Границы TZ §8: `results/AT8/AT8_7_feas.json` не тронут (sha256
   09644e53…a4225c), paper.md без AT8_7.

## STOP
Сомнение → запись в ревью, не правка. Если что-то из (1)–(4) не закрыто
или есть регрессия — VERDICT: REVISE с конкретикой. Если всё закрыто и
вердикт устойчив — PASS.

Финал файла: `VERDICT: PASS|REVISE|FAIL`, затем `AT8_7_MAIN_REVIEW_R2_DONE`.
