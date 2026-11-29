# АРТЕФАКТ-РЕВЬЮ STRAYED A3 (E-6: три нуля + мощность)

Роль: внешний ревьюер артефактов (prism-reviewer). Проверять АКТУАЛЬНЫЕ файлы на
диске (sha256 — пересчитать и сверить). Итог — файл `docs/dynamic/A3_artifact_review.md`
с VERDICT (PASS/REVISE/FAIL) и финальным маркером `A3_REVIEW_DONE` в конце
вывода И файла.

## Контекст
TZ: `docs/dynamic/TZ_STRAYED_A3.md` (v1.1 — PASS с MINOR-1/2, применены).
Runbook: `docs/dynamic/STRAYED_RUNBOOK.md`, задача A3 (№17).
Модель эксперимента (CPU, только форварды, store не перепущен):
- (i) Procrustes/cos `h_L↔h_S` по 11 парам слоёв в voc-пространстве
  (`c = (h_LᵀM h_S)/sqrt((h_LᵀG_LL h_L)(h_SᵀG_SS h_S))`, M=E_LᵀE_S); bootstrap
  (юнит=сэмпл, B=2000, seed 0): CI c̄_l + 55 попарных разностей; power_count;
  null_informative = (power_count ≥ 2).
- (ii) Новый прогон: δ = z_L − z_S (финальные логиты), KL_actual = Σ p_L(log p_L −
  log p_S), KL_first = ½δᵀ(diag(p_L) − p_L p_Lᵀ)δ — в закрытой форме
  p_L·d² − (p_L·d)² (без (V×V) матрицы, V=248320); ρ(KL_first, KL_actual) +
  Fisher CI (n=16). Реанализ E-6: ρ_l = Spearman(gap_l, kl_final) только для 5
  несентинел-пар (6 sentinel — «undefined (gap constant)», не NaN) + Fisher CI.
- (iii) Из E-6-артефакта: sentinel-пары (gap ≡ 1.0) — ожидается 6;
  rho_excl = Spearman(kl_lens_means_excl, gap_means_excl) + Fisher CI (n=5,
  se=1/√2).
- Сэмплы: load_calibration_data(4B, max_length=64, min_length=32, n=16) — пина НЕТ,
  поток с Hub (pool_fp=d2ef428e2913f475), НЕ воспроизводимы в E-6-прогоне;
  per-сэмпл контрасты не пересекают прогоны.

## Проверяемые файлы (sha256 — пересчитать)
1. `experiments/_audit_checks/a3_e6_nulls_power.py` (скрипт, r3)
2. `results/e6_nulls_power.json` (артефакт)
3. `docs/dynamic/STRAYED_A3_RESULT.md` (сводка, маркер A3_DONE)
4. источники: `results/exp6_kl_baseline.json` (sha256 обязан =
   `165922eceec87c90e9e77d4553bb3261d130e365fb0d9cdb4b417841e7af1d9c`),
   `docs/dynamic/TZ_STRAYED_A3.md` (v1.1), trackio-лог
   `/tmp/e6_nulls_power_r3.log` (RUN_PROVENANCE: status ok, started/finished),
   `prism/calibration.py` (load_calibration_data, extract_embeddings).

## Чек-лист
### (i)
1. 11 пар = layer_pairs E-6 (0→0, 3→2, 6→4, 9→7, 12→9, 15→11, 18→13, 21→16,
   24→18, 27→20, 30→22) — assert в скрипте + сверка с E-6-артефактом (exec).
2. Формула (i): перепроверить на синтетике (V=5000, D=2560/1024, seed 0):
   max|c_MG − cos(E_L h_L, E_S h_S)| < 1e-9 (Procrustes для пары векторов = cos).
3. power_count = число из 55 пар с CI вне 0; null_informative = (power_count ≥ 2)
   (runbook-критерий); CI — bootstrap B=2000 seed 0 (детерминизм: повторный
   вызов = те же CI).
4. Целостность per_layer: n=16 на каждой паре.

### (ii)
5. KL_first closed-form: сверка с явной (diag(p)−ppᵀ) матрицей на синтетике
   (V=4000, seed 0) — max abs diff < 1e-12+…; численный Hessian KL = diag(p)−ppᵀ
   (<1e-6, e=1e-4) — self-test в артефакте (5/5 true).
6. Новый прогон: ρ(KL_first, KL_actual) + CI — пересчитать Spearman из
   per_sample-векторов артефакта (exec).
7. Реанализ: 6 sentinel — «undefined (gap constant)» (НЕ NaN — проверка raw
   JSON: литерал NaN отсутствует); 5 несентинел-пар — ρ_l + CI (per-сэмпл
   spаренность: gap_per_layer[p][s] и kl_final_per_sample[s] одного прогона —
   сверить с E-6-артефактом: lengths 16, mean(gap_per_layer[p]) ≡
   gap_means[p] из E-6).
8. Спаренность E-6: пересчитать ρ по 11 точкам (11 пар: gap_means vs
   kl_lens_means) = spearman_kl_vs_bridge поля E-6 (−0.0942) — сверить.

### (iii)
9. Sentinel-пары: ровно 6 пар с ВСЕМИ 16 gap = 1.0 (exec из E-6-артефакта);
   excluded = 5 (18→13, 21→16, 24→18, 27→20, 30→22).
10. rho_excl = Spearman(kl_lens_means_excl, gap_means_excl) + Fisher CI
    (n=5: z=atanh(r), se=1/√2, ±1.96 se, tanh-обратное) — пересчитать (exec).
    Ожидаемый порядок: rho_excl ≈ +0.10, широкий CI (ревью TZ дало [−0.542,
    +0.668] при ±1.0·se — это ошибка ревьюера; правильный CI при ±1.96·se
    шире: ≈ [−0.86, +0.90]; проверить, что артефакт использует ±1.96).

### Provenance / процесс
11. e6_store_sha256 в артефакте = фактический (sha256sum); script_sha256;
    git_commit; started_at = реальный старт (сверить с trackio-логом
    /tmp/e6_nulls_power_r3.log: started_at в RUN_PROVENANCE ≈ started_at
    артефакта, finished_at ≈ finished, duration ~180 с); self_test 5/5.
12. Store не перепущен: results/exp6_kl_baseline.json НЕ изменён
    (sha256 = 165922ec…; git status).
13. Сводка: A3_DONE в конце; все числа сводки = артефакту (spot-check 5 чисел);
    «предсказанный мостом» — пометка, что в (ii)-новом моста нет (NIT-3 TZ).
14. Скрипт: r2/r3-ревизии задокументированы (docstring); assert-ы;
    dump_json_atomic; CJK-гейт по файлам (grep -nP CJK-диапазоны).

## Формат ответа
`docs/dynamic/A3_artifact_review.md`: заголовок, VERDICT, чек-лист с ✓/✗ и
exec-числами, замечания (MAJOR/MINOR/NIT), финальный маркер `A3_REVIEW_DONE`.

ПРАВИЛА: только чтение + exec-проверки (без мутаций); все числа — из файлов;
сомнение → зафиксировать в замечаниях.
