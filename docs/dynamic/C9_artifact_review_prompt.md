# Артефакт-ревью: STRAYED C9

Ты — внешний ревьюер артефакта эксперимента STRAYED C9 (prism,
/home/survivor/work/prism). Эксперимент: disk-only реанализ кэша exp27b
(средний угол/overlap подпространств J, trF/D, C_F, nulls). Проводится ПОСЛЕ
само-ревью заказчика. Лимит — 12 минут.

## Читаешь (только эти файлы)
1. results/e28_e29_angles_nulls.json — проверяемый артефакт.
2. experiments/_audit_checks/c9_e28e29_angles_nulls.py — генератор
   (факт: формулы, гейты, provenance-логика).
3. docs/dynamic/TZ_STRAYED_C9.md — TZ (v1.1+R2-фиксы): §1 (метрики), §2
   (провенанс-факты), §3 (метод), §4 (гейты), §5 (формат).
4. results/exp28_leaf_structure.json — только: layers[L].r_sweep (для
   G1/artifact_vs_disk), manifest (sha-16).
5. results/exp29_fisher.json — только: layers[L].T_eff, intra.lag1.cf,
   intra.lag1.c, manifest.
6. results/_audit_checks/null_registry.json — N1/N5/N6/N8.
7. docs/ref-exp.md — ТОЛЬКО «### E-28» и «### E-29» (числа карточек).

НЕ читать: .trackio, git log, /data (запрещено — provenance-факты в TZ),
/tmp, docs/dynamic/*REVIEW*.md (кроме, возможно, TZ-ревью для сверки
замечаний), другие results/*.

## Чек-лист
1. **Независимый пересчёт (обязательно, exec'ом в torch/python)**:
   (a) L23, 1 док: top-16 правых подпространств, max_angle/mean_angle/
   overlap — сравнить с layers.23 в артефакте (один док — порядок/
   дисперсия; лучше 2 дока из разных доменов);
   (b) L6: trF_D s128_norm по ВСЕМ 32 докам (формула из TZ §1.3) →
   n8_proposal.new_main; (c) overlap_null MC (B=2000, seed 42, QR gauss)
   → nulls.overlap_null_mc + assert vs analytic; (d) cf_lag1 L6 s128
   по всем 32 докам (формула TZ §1.4) → layers.6.cf_lag1.s128;
   (e) G1: |card Δ_SVD − exp28 delta_mean(r16)| ≤ 0.002 для 6 слоёв.
   Расхождение любого пересчёта > 1e-4 (для (a) — 0.01 на уровне одного
   дока) = MAJOR.
2. **Гейты**: G1/G2/G3 пересчитать из артефакта; verdict = конъюнкция;
   G2_min_diff_by_variant — 4 варианта, min указан верно; «ожидаемый
   исход» не подменяет вычисление.
3. **Провенанс**: cache sha16/mtime/source/rebuild_flag (L19 = оригинал,
   остальные ребилд 2026-10-06 — сверить с artifact_manifest_match);
   card_vs_artifact (E-28 совпадение, E-29: C совпадает, cf_match_layers
   = [19,22], teff_matches = false); N8-запись дословно (null_value,
   formula, note).
4. **Числа артефакта vs TZ §2**: pre_checks (списки углов/trF) —
   непротиворечивы; L19 raw-варианты = null + raw_available = false
   (P128_RAW нет в оригинальном кэше — TZ §1-ограничение).
5. **Формат (TZ §5)**: все поля на месте; allow_nan — нет NaN в JSON
   (grep); machine r1; machine_note содержит историю.
6. **Сводка** docs/dynamic/STRAYED_C9_RESULT.md: таблицы = артефакту;
   N8-предложение (old 0.00810546875, new 0.05700038593658974 +
   провенанс); «Что НЕ доказано» — не выходит за пределы артефакта.
7. **Свободные наблюдения**: что-то в артефакте, что противоречит TZ или
   само себе (целенаправленно не искать).

## Формат
Файл: docs/dynamic/C9_artifact_review.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-7: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика (ключ
  артефакта, ожидаемое/фактическое)
- Ponytail: 1-2 строки (что не пересчитано намеренно)
- Последняя строка: C9_ARTIFACT_REVIEW_DONE

Маркер — в конце вывода И в файле.
