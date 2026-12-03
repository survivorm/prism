# Внешнее ревью R1-A2 — КОД vs ТЗ §2.2 (анализ): `e16s_sb3a_layers.py`

Роль: независимый ревьюер (часть A2 из трёх: ты — §2.2; §2.1/§3 — часть A1; §4-7 — часть B,
готова). Запускать прогон НЕ надо — только чтение. Пиши файл ЧАСТЯМИ (write, затем
`cat >> ... <<'EOF'` через bash), финальный ответ — 5 строк максимум + маркер.

## Читай
1. `docs/TZ_E16S_SB3A.md` (r3; секция §2.2 — ядро: оценщик, LOO, метрики, guard'ы, запрет
   смешения шкал).
2. `experiments/e16/e16s_sb3a_layers.py` — код: `fold_grams`, `sse_gramm`, `loo_select`,
   `analyze_layer`, `M.solve_ridge/M.lam_abs/M.deff/M.kfold` (импорты из
   `experiments/e16/e16s_sb2_sweep.py`).
3. `experiments/e16/e16s_sb2c_relation.py` — `d_eff_ridge` (стр. ~181) и `loo_curve` (конвенция
   λ-сетки и R² против H_F) — сверь, что SB3a повторяет конвенцию, а не изобретает.
4. `results/E16s/sb3a_selfcheck_r1.json` — self-check (23 chk; в т.ч. analyze_layer_full,
   rescue_disk_se_recalc, rescue_disk_recalc, gramm-тождества).

## Проверяй (только твой скоуп)
1. **§2.2 оценщик**: ОДИН оценщик id_dense `A_l = I + (G+λI)⁻¹(B−G)` (pooled, по всем 30748);
   zero_dense — только диагностика при ТОМ ЖЕ λ; никакого другого класса моделей.
2. **LOO**: 8 фолдов M.kfold; λ по pooled-LOO-R², критерий R² против H_F; пофолдовые SSE
   при лучшем λ (id и zero); сетка λ — конвенция c1 (LAM_GRID_REL — сверь с c1/sweep).
3. **Грамм-форма**: `SSE_k(A) = tr(G_Y,k) − 2·tr(AᵀB_k) + tr(AᵀG_kA)` — без материализации
   предикта; скалярные fp64-накопители; сверь алгебру (tr(AᵀG_kA) — полный квадрат, не
   только диагональ).
4. **Метрики слоя** (таблица §2.2): rel_gap, abs_gap, rms_F, r2_loo(λ*), rescue_disk + SE
   (sd/√8 по пофолдовым 1−sse_loo/sse_id), rescue_disk_zero + SE, r2_loo_grid, lam/lam_abs,
   deff_ridge, deff_H_F, dist_I; guard → null (не NaN).
5. **Guard'ы**: `tr(G_Y)>0` и `SSE(I)>0` на фолд → слой null + deviations; приоритет исходов
   «guard → null → G-degenerate → STOP» (сверь с кодом гейта degenerate — без `not interrupted`).
6. **Запрет смешения шкал**: нигде в анализе нет порогов c1 (0.02/0.01) к rescue_disk;
   rescue_disk публикуется без клампа.
7. Self-check покрывает: gramm-формула vs прямая (≤1e-12), sse_gramm vs SSE_predict,
   полный Gram = сумма фолдовых, rescue_disk(I)==0 по данным (не 1−x/x), полный путь
   analyze_layer, SE-пересчёт.

## Формат (ФАЙЛ: `docs/dynamic/SB3A_CODE_REVIEW_R1_A2.md`)
- Шапка: файлы.
- `VERDICT: PASS | REVISE | FAIL`.
- `[MAJOR] n:` / `[MINOR] n:` / `[ОК n]` — коротко, со строчками кода и §ТЗ.
- Итог 1–2 строки.
- ПОСЛЕДНЯЯ СТРОКА файла И вывода: `SB3A_CODE_REVIEW_R1_A2_DONE`.
## Ограничения
- Писать только в `docs/dynamic/SB3A_CODE_REVIEW_R1_A2.md`. Числа — только из файлов.
- Сомнение → [MINOR] с вопросом. Файл не на месте → VERDICT: FAIL + маркер всё же.
