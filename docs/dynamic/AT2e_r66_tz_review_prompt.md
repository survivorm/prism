# TZ REVIEW — AT2e r6.6 (fixes + reporting, disk-only, no T4 re-run)

## Задача
Ревью чистого TZ r6.6-блока. r6.6 — **disk-only fixes+reporting ревизия БЕЗ T4
re-run** (аналог r6.4 = «r6.3 + только отчётные поля», но без re-run): закрывает
3 MINOR + 1 NIT из внешнего ревью артефакта r6.5 + добавляет r6.5-поля в
summary-генератор + фиксирует итоговый r6.5-вывод. **Вердикт-машина r6.5 НЕ
меняется** (0.3-гейт-драйвер не тронут); T4-артефакт r6.5 авторитетен, не
перепускается.

## Что читать (актуальные файлы)
1. `docs/AT2e_prereg.md` — **r6.6-блок** (строки ~588–640, после r6.5-блока (и))
   + правки r6.5-блока: строки ~529–537 (cos_gate_r65 = GLOBAL p90, n=60).
2. Внешнее ревью r6.5 (источник MINOR/NIT): `docs/dynamic/AT2e_artifact_review_r65.md`
   (MINOR 1/2/3 + NIT 4).
3. Артефакт r6.5 (авторитетен): `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json`
   (machine=r6.5, machine_subrevision=r6.5; 20 клеток: 16 primary + 4 null,
   recovery=0; A_Q=0.0 для всех; cos_gate_r65=0.2487 n=60; qfut 14/14; 10F+4SHO+2NT).
4. Summary-генератор: `experiments/at2/at2e_artifact_summary.py` (в HEAD — БЕЗ
   r6.5-полей; r6.6 — в working tree уже добавлены sham_fpr/qfut-блоки, +126 строк,
   незакоммиченны; сводка с ними уже закоммичена в f7cbc3d).

## Критерии
- **C1 (scope):** r6.6 — disk-only, БЕЗ T4 re-run. Нет нового T4-артефакта.
  Verdict-машина r6.5 не меняется (0.3-гейт-драйвер не тронут). T4-артефакт r6.5
  не перепускается. Вердикты НЕ пересчитываются (правило решения не меняется
  задним числом — AGENTS p.10).
- **C2 (MINOR закрыты):** (1) MINOR-1 — summary-генератор получает r6.5-блоки
  (per-cell sham_fpr A_Q/cos_Q/real_tprime_no_steps; global cos_gate_r65 + n;
  per-cell qfut_pct) + перегенерация сводки. (2) MINOR-2 — TZ «21×3=63»→факт
  60 (recovery=0), НЕ do-fit. (3) MINOR-3 — cos_gate_r65 явно GLOBAL p90 (не
  per-cell). (4) NIT-4 — machine_subrevision УЖЕ есть (r6.5), без изменений.
- **C3 (вывод):** итоговый r6.5-вывод (A_Q=0 для всех 20 клеток → 1d-gap 0.3-
  гейт = тест оптимизатора, НЕ scratchpad-специфичность; H₁ не подтверждено;
  Sham-FPR не разделяет H₁/H₀ в предсказанном направлении) — report-level,
  НЕ смена вердикта; «входные данные для r6.7».
- **C4 (consistency):** r6.6-блок не противоречит r6.5-блоку (n=60, global p90,
  recovery=0, A_Q=0, cos_gate_r65=0.2487); summary-генератор — чистая функция
  от артефакта (allow_nan=False, artifact_io); нет новых гейтов/драйверов.
- **C5 (машина/провенанс):** machine=r6.5 остаётся (артефакт авторитетен);
  r6.6 — ревизия репортинг-инструмента + TZ-формулировок, НЕ новая
  verdict-машина.

## STOP-правило
Сомнение/несуверенность → STOP + запись в NOTES, не угадывать.

## Формат
В конец файла:
```
VERDICT: PASS | REVISE | FAIL
[замечания: MAJOR/MINOR/NIT с номерами]
TZ_R66_REVIEW_DONE
```

## Ограничение
Только ЧТЕНИЕ файлов + запись ревью. НЕ менять артефакты/код/TZ.
