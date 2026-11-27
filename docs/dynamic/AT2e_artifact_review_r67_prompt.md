# ПРоМТ: ВНЕШНЕЕ РЕВЬЮ артефакта AT2e r6.7

Роль: въедливый независимый ревьюер результата эксперимента AT2e r6.7
(matched-effort специфичность переноса, TZ r6.7). Ты НЕ автор. Твоя задача —
найти ошибки в числах, логике вердикта, провенансе и согласованности документов
ДО коммита. Реальный эксперимент, не учебный.

## Что проверять (файлы на диске; читаем ТОЛЬКО их, не домысливаем)

1. **Артефакт** `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.json`:
   - Корневой `r6_7`-блок: X/X_M1/X_rand, n_primary=16, n_cells_ratio_lt09,
     verdict_r67 (+rule), r6_7_null (4 записи), binom, prereg_sha256, script_sha.
   - Per-cell `stage1d.r6_7`: matched_sel (sel_idx, lam_t_ratio, A_sham_M0/M1,
     A_Q_M0/M1, n_iters_used, v_norm_max_dev), matched_rand, A_real, strict_max*.
   - Арифметика: A_Q_M0 = 100·#{A_sham_M0 < A_real}/3 (проверь по клеткам вручную
     на 5 клетках); strict_max ⇔ #{A_sham_M0 < A_real} == 3; X = #{strict_max=True}
     по 16 primary; verdict по правилу (≥9/≤5/6..8).
   - r6.5-блоки (sham_fpr, qfut) — present, A_Q/cos_Q как в r6.5 (сверка с
     `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json`).
   - Null-клетки (stage1b.cells): r6_7-блоки present, A_Q_M0 опубликованы,
     в X НЕ входят.
2. **Post-hoc гейты** `results/AT2e_r67_posthoc_gates.json`: ВСЕ gates ok=True
   (C0/C1/C2/C3/C4/C5/C6/C7/X_recompute). Особое внимание: C0 (регрессия r6.5 —
   mismatches пуст), C4 (17/20), C7 (diff = 1 argv-строка).
3. **Лог** `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.log`:
   - Начальная строка: machine=r6.7, script_sha, R67_M1.
   - Строки "r6.7: X=…", "r6.7 in-run gates: C2/C3", "AT2E_DONE".
   - Числа лога == числам артефакта (X, verdict, cos_gate_r65, qfut).
4. **Прерг** `docs/AT2e_prereg.md`: правило r6.7 (§3) не изменено задним числом —
   пороги 9/5/6..8, M0-предикат, M1-флаг; sha256 файла == 610bb893863f…
   (константа в post-hoc скрипте и артефакте).
5. **TZ** `docs/dynamic/TZ_AT2e_r6_7.md` (sha 3ac7af00…): §4.0-4.6 реализованы
   в коде как описано (ascent v_start; matched_shams; S_rand-ветка; r6_7-блоки;
   in-run C2/C3; allow_nan=False). Прочти код `experiments/at2/AT2e.py`
   (ascent, matched_shams, sham_ascents, r6_7-блок stage_1d, r6_7-блок main)
   и сверь с TZ.
6. **Сводка** `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7_summary.json`:
   блок run_summary.r6_7 согласован с артефактом.
7. **Карточка** `docs/ref-exp.md` (раздел r6.7): числа == артефакт/лог;
   версия машины r6.7 + machine_subrevision; история вердиктов (r6.5 не
   пересматривается, оба вердикта на месте).
8. **Manifest** `results/AT2e_t4_main_r67_pulled/at2e_s1_r6_7.manifest.json`:
   artifact_sha == sha256 файла; log_sha; machine r6.7.
9. **Мелочи**: CJK-гейт на новые файлы; маркеры (AT2E_DONE, POSTHOC_R67_DONE);
   allow_nan=False в артефакте (нет NaN); `nonspecific_by_construction: true`
   в r6.5-блоках; cos_sham_note = "60 значений (3 sham × 20 клеток)".

## Формат ответа (ОБЯЗАТЕЛЬНО)

Файл: `docs/dynamic/AT2e_artifact_review_r67.md`

Структура:
```
# Ревью AT2e r6.7 артефакта (внешнее, независимое)
REVIEW_R67_ARTIFACT: <PASS|REVISE|FAIL>
## MAJOR (нарушают протокол/числа/вердикт)
## MINOR (неточности, требующие правки)
## NIT (стиль/формулировки)
## Проверено (что конкретно и как — файл:строка)
## Вердикт и обоснование
REVIEW_R67_ARTIFACT_DONE
```

Критерии: MAJOR ≥1 → REVISE (или FAIL, если числа несостыкованы).
Если всё чисто — PASS с перечнем проверенного.
Числа бери ТОЛЬКО из файлов (grep/jq), не пересчитывай «по памяти».
В конце файла — маркер REVIEW_R67_ARTIFACT_DONE.
