# Промт: внешнее ревью АРТЕФАКТА r5 (at2e_s1_r5)

Ты — внешний ревьюер. Объект: T4-main r5 артефакт AT2e (TZ r6.1, код r5).
Бюджет: ≤40 минут. Spot-check по 1–2 клеткам на пункт, не полный пересчёт.
Не правь файлы (только читай). КД: /home/survivor/work/prism.
Интерпретатор: .venv/bin/python.

## Объекты
- Артефакт: `results/AT2e_t4_main_r5_pulled/at2e_s1_r5.json` (4.3M)
- Лог: `results/AT2e_t4_main_r5_pulled/at2e_s1_r5.log`
- Сводка: `results/AT2e_t4_main_r5_pulled/at2e_s1_r5_summary.json`
- Канон: `docs/AT2e_prereg.md` (блок r6.1 — строки 55–120), TZ §3/§6
- r4-база (сверка): `results/AT2e_t4_main_r4_pulled/at2e_s1_r4.json`
- Смок: `results/AT2e/at2e_smoke_r5.log` (21 PASS, AT2E_SMOKE_DONE)
- Код: `experiments/at2/AT2e.py` (sha 82eedb7c — сверь с header артефакта)

## Заявленные результаты (проверить)
1. **Headline: SCRATCHPAD_CANDIDATE** (оба дерева): 4 FOUND (c0/c8/c14/c15),
   7 SHO (c1/c2/c5/c6/c7/c10/c12), 5 NT (c3/c4/c9/c11/c13); 11 FOUND+SHO
   в 4 доменах (chat/code/math/wiki). n_found 4 ≥ 2, docs 4 ≥ 2.
2. **c1 — заявленное заранее правило сработало**: A₈ = 0.581 ≥ 0.265 →
   k8 шумовой (noise=[8]), c1 → SHO; PLUS: disagree=[7] (внеоконное
   расхождение k7 — report-only, blocked=False). Проверить: s₈=0.5456,
   thr_a = 3·0.5809·floor/max(q₈,floor) (Q₈=1.276), thr_e = 3·5.9851·floor/…;
   оба порога НЕ пройдены → шумовой. A₈ = 2·(ULP32·zmax₈)²·pmax₈/floor —
   пересчитать из `verify.s_floor.analytic_per_k` (поле в артефакте —
   TZ r6.1 (б)) + zmax/pmax из `floor.at_t`.
3. **c9 — новый механизм двойного порога**: s₈=4.21 > thr_a=1.54 (аналитика
   пройдена), s₈ < thr_e=13.27 (эмпирика не) → расхождение в окне →
   blocked → NT (r4: SHO). Пересчитать.
4. **c4 — L2_below_band (side effect N_ASCENT 16)**: L2=1.8434 < 1.9
   (r4: L2=1.9607 в банде → FOUND). v* другой: λ 35.96 vs 25.59. Проверить
   `verify.linear.fail_cause = L2_below_band`, ascent_stop=power_limit
   (16 ит.).
5. **c15 SHO→FOUND**: механизм (что прошло: pos-spec/1d/κ?).
6. **c6 NT→SHO**: механизм (κ-распорог? L2?).
7. **S_floor 18 направлений**: `verify.s_floor.n_dirs = 18`,
   `probe_md5s` 17 (v* + 16 gQR), `analytic_per_k` все 9 k, `degenerate_k`
   (R1-гард) — сколько клеток? детерминизм: два прогона? (в артефакте один
   — проверить md5s на уникальность/повторы).
8. **N_ASCENT 16**: ascent_table 16/16 `stop=power_limit, stop_iter=16`,
   `rel_gn_last` 16/16 не-null (0.40–0.68 — «power-limited, не сошлось» —
   ограничение раунда по TZ r6.1 (в), перепуск 3-го раза НЕ бюджетировать).
9. **Детерминизм vs r4-нерасширенные ветки**: baseline md5, floor_global
   (r5: 1.3329e-11 vs r4 1.3329e-11?), eps0 c8 (r4: 5.0259e+00? сверь),
   b0_qt_alo_median c8. Если код r5 не трогает ветку — значения обязаны
   совпасть (cell 8: r4 eps0=5.0271e+00 в смоке, в main r4 — сверь).
10. **Сводка-фиксы r12**: `unchanged_n` (r4-баг был 17 vs 16) — теперь
    согласован с counts (сумма = 16); `tprime_gain_margin_na=true`
    (r5: max_needed ≤ 1); `property` — r5-текст; `fail_cause` по NT-клеткам
    (c9/c13: kappa_blocked_window; c4: L2_below_band); `rel_gn_last` 16/16.
11. **Recovery: 3 записи** (c9/c4/c13 — NT-клетки). exploratory, не входят
    в headline (N3) — проверить, что tree-счётчики считают только primary.
12. **Тайминг**: started/finished в header — 14:29:34 → 15:55:44 = 86.2 мин
    (смета TZ r6.1 (д): ~71 мин main — расхождение +15 мин: допустимо?
    TZ пишет «консервативно» — зафиксировать факт).

## Формат (ФАЙЛ: docs/dynamic/AT2e_artifact_review_r5.md)
```
# Ревью АРТЕФАКТА r5 (at2e_s1_r5)
## 1..12 (СОВПАДЕЛО/РАСХОДИТСЯ/НЕ ПРОВЕРЕНО + значения)
## NOTES (STOP/НЕ ПРОВЕРЕНО)
## VERDICT: PASS | REVISE | FAIL
```
MAJOR — только: headline-число расходится с пересчётом; заявленное заранее
правило c1 не воспроизведено из артефакта; детерминизм нарушен (общие ветки
r4 vs r5); κ-гейт считает не то (формула TZ ≠ результат в артефакте);
сводка расходится с артефактом. VERDICT: PASS — можно коммитить.

**Финальный маркер (конец вывода И конец файла): REVIEW_ARTIFACT_R5_DONE**
