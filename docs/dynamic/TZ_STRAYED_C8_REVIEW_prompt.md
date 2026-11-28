# TZ-ревью: STRAYED C8 (компакт, ≤12 мин)

Ты — внешний ревьюер. ТЗ: `docs/dynamic/TZ_STRAYED_C8.md` (v1.0). Читаешь
ТОЛЬКО файлы на диске. **ЗАПРЕТ**: НЕ изучать .trackio-БД (261 config — это
чужие прогоны), логи /tmp, git-историю, prism/*.py — только файлы из списка.
Время: ≤12 минут; что не успел — пометь «не проверено» (не MAJOR).

## Проверить (по пунктам, каждый — короткая выдержка)
1. **Runbook-соответствие** (`docs/dynamic/STRAYED_RUNBOOK.md`, строка C8):
   «нули r/K и r/D для overlap (сверить с N5/N6)» = TZ §2.1; «ρ без sentinel
   с CI (bootstrap по документам, N документов указать)» = TZ §2.2 (N=8,
   B=10000); «таблица ρ(r) с CI для всех r из уже сохранённых данных» = TZ §2.3
   (6×4=24). «Приёмка: оба нуля совпали (или расхождение объяснено)» = TZ §3/§7.
2. **Числа (пересчитать из файлов)**:
   (a) `results/exp13_domain_esg.json`: monotonicity = −0.8944271909999157
       (все 4 домена — сверить 4 значения); sentinel-слои 0/6/12: per_sample
       min = max = 1.0 (N=8) — сверить для wiki; N = 8.
   (b) `results/exp38d_holonomy_spectrum.json`: 24 ячейки metrics[L][r]
       .trH_vs_omega {rho_median, n_positions=32, p_med} — пересчитать
       24/24 (6 слоёв × 4 r).
   (c) `results/_audit_checks/null_registry.json`: N5 (analytic 0.125,
       null_value 0.12489893922501748, sd 0.01884787232316314, K=64, r=8,
       n_draws=2000) и N6 (analytic 0.099609375 = 102/1024, r1=12, r2=102 —
       ДРУГАЯ пара, не для r=8) — сверить; TZ §1.2 правильно отличает N5/N6?
3. **Аналитика (TZ §2.1)**: r/K = 8/64 = 0.125; r/D = 8/1024 = 0.0078125;
   MC-критерий |mean − analytic| < 3·sd при 2000 дро — воспроизводимо?
4. **ρ без sentinel (TZ §2.2)**: 2 точки → Spearman ±1 (вырожден) — верно;
   bootstrap (ресемплинг 8 доков, B=10000, slope = mean(L24)−mean(L18),
   CI95 percentile) + Clopper–Pearson (binomtest) — воспроизводимо; честная
   формулировка «мало точек, знак совпадает» — в TZ?
5. **CI Fisher (TZ §2.3)**: tanh(atanh(ρ) ± 1.96/√(n−3)), n=32 — верная
   асимптотика для correlation CI; per-doc пар нет — ограничение зафиксировано;
   24/24 = гейт?
6. **Машина/провенанс (TZ §4)**: disk-only реанализ — trackio НЕ создаётся
   (правило 7.2 про прогоны; прецедент C2/C3/C4 — в их коммитах нет
   trackio-ранов); machine_note; script_sha256; 4 sources с sha256.
7. **Запуск (TZ §5)**: не run_one.sh (disk-only, ~1 мин; прецедент C2/C3/C4
   гонялись напрямую — сверь: C2/C3/C4 скрипты в _audit_checks запускались
   без run_one.sh); лог /tmp/c8_run.log.
8. **STOP (TZ §6)**: 4 критерия достаточны? (ρ с sentinel ≠ −0.8944 ±1e-6;
   MC r/D mean > 0.02; <24 ячеек; NaN per_sample).
9. **Целостность**: противоречия §1–§7; артефакт results/exp13_e38d_null_ci.json
   = runbook; C8_DONE — последняя строка сводки (TZ §4).

## Формат (ФАЙЛ docs/dynamic/TZ_STRAYED_C8_REVIEW.md)
Header: `# TZ STRAYED C8 review`, дата, sha256 TZ-файла. Пункты 1–9:
PASS/REVISE + выдержка (коротко). Замечания: MAJOR/MINOR/NIT. Итог:
`VERDICT: PASS|REVISE|FAIL`. Финальная строка: `TZ_C8_REVIEW_DONE`.
Стоп-условие: сомнение в воспроизводимости MC/bootstrap/CI → REVISE.
