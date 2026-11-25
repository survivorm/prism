# Ревью АРТЕФАКТА AT2e r6.5 (T4 main) — КРАТКО

Ты — въедливый ревьюер АРТЕФАКТА. Цель: доказать, что артефакт самодостаточен
(disk-only) и что заявленные в TZ r6.5 свойства выполнены; найти согласованность
между кодом, TZ, артефактом, summary, логами.

**ВАЖНО (объём):** НЕ читай целиком артефакт (>8MB) — только точечные факты
python-однострочниками. Ответ: НЕ более 500 слов.

## Канон-файлы
- `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json` — АРТЕФАКТ (объект).
- `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.log` — лог (маркер AT2E_MAIN_DONE).
- `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5_summary.json` — summary.
- `docs/AT2e_prereg.md` — TZ блок r6.5 ((а)–(и)).
- `experiments/at2/AT2e.py` — код (gqr_seed_for/sham_ascents/stage_1d/r6_5_diag).
- `results/AT2e_t4_main_r64_pulled/at2e_s1_r6_4.json` — r6.4 (сверка: флипы вердиктов
  обязаны объясняться ТОЛЬКО сменой gQR-базы; 0.3-гейт не менялся).

## Факты r6.4 (для сверки)
9F+4SHO+3NT (primary 16); global SCRATCHPAD_CANDIDATE; stage1b ARCHITECTURE;
cos 0.002–0.299 (0/21); A_transfer ∈ [0.002, 0.967]; wall 70.3 мин.

## Чек-лист (по одному предложению)
1. **Машина/провенанс**: machine/machine_subrevision=r6.5; RUN_NAME=at2e_s1_r6_5;
   script_sha=sha256(локальный AT2e.py)?; manifest.sha=sha256(артефакт на диске)?;
   invariants r6_5_gqr_docL/r6_5_sham_fpr=True; wall (смета 125–140 мин).
2. **gQR re-якорение (а)**: b0.gqr_seed per (doc,L) = 0..7 (8 пар); null (c100-103) =
   1235..1241; B0(t32)=B0(t96) — сверка vecs_b64 для (doc,L) пары (тот же b64 на обеих
   позициях)?; labels[16]="gqr_docL" (trained) / "gqr_null" (null)?
3. **Sham-FPR (б)**: per клетка sham_fpr — 3 ascents, A_Q=100·#{A_sham<A_real}/3
   (пересчитай САМ для нескольких клеток), cos_Q, would_be_1d_pass_sham=(A_Q≥75);
   real_tprime_no_steps для c3/c11 (len(traj)=0); cos_gate_r65=p90(63 cos_sham)
   (пересчитай); r6.5-пасс pos_robustness по 0.95 (НЕ cos_gate_r65)?
4. **qfut (в)**: r6_5.qfut — n_primary_found_sho, n_qfut_pass (qfut_pct≥50), per-cell;
   сверь с cells.*.b2.qfut_pct.
5. **Verdict-машина (г)**: 0.3-гейт — драйвер (не меняется); флипы r6.5 vs r6.4 —
   объяснимы сменой gQR-базы (ПЕРЕЧИСЛИ флипы и их причину: gQR); κ r_D, null,
   A3-pencil — как в r6.3/r6.4?
6. **Согласованность summary**: sham_fpr/qfut/cos_gate_r65 блоки summary = артефакт;
   pos_robustness по 0.95.
7. **Новые дефекты**: что в TZ r6.5 не исполнено кодом? Несоответствия полей?
   Размер артефакта (≤10MB)? audit_nonfinite пуст?
8. **Научный исход (коротко)**: A_Q per клетка — FOUND vs NT/null (H₁ прогноз:
   FOUND высокий A_Q); cos_gate_r65 значение; qfut pass-число.

## Формат (ФАЙЛ: docs/dynamic/AT2e_artifact_review_r65.md)
- Проблемы: BLOCKER/MAJOR/MINOR/NIT (цитата/число, проблема, фикс).
- OK-пункты (кратко, с числами). **VERDICT: PASS|REVISE|FAIL.** Финал:
  `AT2E_ARTIFACT_REVIEW_R65_DONE`.

## Правила
- Чтение + read-only python-однострочники (без экспериментов/git/правок чужого);
  запись ОДНОГО файла. Числа — из артефактов/логов/кода, не из памяти. Маркер — в
  конец файла И stdout. Не более 500 слов.
