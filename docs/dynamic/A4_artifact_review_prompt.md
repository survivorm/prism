# Артефакт-ревью: STRAYED A4

Ты — внешний ревьюер артефакта эксперимента STRAYED A4 (prism,
/home/survivor/work/prism). Эксперимент: E-34/E-30 — PR по |Δoff²|-весам +
срезы all/sentinel + ρ_gf vs N3. Проводится ПОСЛЕ само-ревью заказчика.
Лимит — 12 минут.

## Читаешь (только эти файлы)
1. results/e30_pr_abs_recalc.json — проверяемый артефакт.
2. experiments/_audit_checks/a4_e30_pr_abs.py — генератор.
3. docs/dynamic/TZ_STRAYED_A4.md — TZ (v1.1: published-числа из JSON, seed,
   срезы, гейты).
4. results/exp30_mode_decomposition.json — published (PR_modes,
   rho_gf_r["128"], sentinel-поля).
5. results/_audit_checks/null_registry.json — только N3_rho_gf_operator_random_J.
6. experiments/e21_30/exp30_mode_decomposition.py — только: decompose_batched
   (подпись/выходы), per_sample_stats, PR-формула, sentinel (SENTINEL_SUM),
   RS_REPORT.
7. docs/dynamic/STRAYED_A4_RESULT.md — сводка.

НЕ читать: .trackio, git log, /data, /tmp, docs/dynamic/*REVIEW*.md (кроме
TZ-ответок), другие results/*.

## Чек-лист
1. **Независимый пересчёт (обязательно, exec)**:
   (a) 1 слой (L6) по кэшу: decompose_batched (import exp30, seed 42,
   threads=1) → off2_full; Δ consecutive (Δ(1) = off²(1)); PR_modes_pos =
   (Σw)²/Σw² (w = Δ/off²(K)); PR_abs_pos = 1/Σw_abs² (w_abs = |Δ|/Σ|Δ|);
   → per_sample_stats (all-срез) → PR_modes/PR_abs med; сверить с
   артефактом (tol 1e-4 для PR_modes = G1; PR_abs — sanity, нового
   published нет);
   (b) sentinel-срез L6: sum(P128_RAW) < 0.5 → sent_frac 0.5071 (2077/4096);
   nonsent/sent срезы — n_positions 2019/2077;
   (c) G1 per слой: |PR_modes(all) − published| ≤ 1e-4 И
   |rho_gf(128)(all) − published| ≤ 1e-4 (5 слоёв).
   Расхождение > 1e-4 (G1) = MAJOR.
2. **Гейты**: G1/G2/G3 пересчитать из артефакта; verdict = конъюнкция;
   G2: N3 из реестра (p_dirichlet 0.020055348547548767 / p_uniform
   0.03222620331167561, assert 1e-12); G3: 0 < sent_frac < 1 per слой.
3. **Срезы**: all = 4096 позиций (per_sample_stats дословно E-30);
   nonsent = sum(P128_RAW) ≥ 0.5; sent = < 0.5; n_blocks_used published
   (all = 32); ratio_vs_null_N3 = med(gf)/N3 (пересчитать для 2 слоёв).
4. **Провенанс**: sources (5 кэшей + exp30 json + full_spectrum +
   null_registry + 2 скрипта, sha256 — пересчитать 2-3 из них);
   machine e30_pr_abs r1; started/finished.
5. **top_mode_verdict**: PR_modes_L22_all (≈4.5534) vs PR_abs_L22_all:
   changed = (PR_modes > 5) != (PR_abs > 5) — пересчитать; note честный
   (основной срез all; published = 4.5534 ≤ 5 = «топ-моды»).
6. **published_comparison**: 5 слоёв, diff ≤ 1e-4; значения = JSON (сверить
   2 слоя).
7. **Сводка**: таблицы = артефакту (5 слоёв × 3 среза); N3; sentinel stats;
   приёмка (меняет ли PR_abs вердикт «топ-моды» L22 + какой срез);
   «Что НЕ доказано» не выходит за пределы артефакта.
8. **Формат**: все поля (params/slices/sentinel_stats/top_mode_verdict/
   published_comparison/meta/verdict); allow_nan — нет NaN/Inf; A4_DONE —
   последняя строка сводки.
9. **Свободные наблюдения**: что-то противоречит TZ или само себе.

## Формат
Файл: docs/dynamic/A4_artifact_review.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-9: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: A4_ARTIFACT_REVIEW_DONE

Маркер — в конце вывода И в файле.
