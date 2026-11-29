# TZ-ревью: STRAYED A6

Ты — внешний ревьюер ТЗ (prism, /home/survivor/work/prism). Эксперимент
STRAYED A6: E-38c negative-control синтетика + новый гейт (локальная
нормировка зазоров спектра J). Лимит — 12 минут.

## Читаешь (только эти файлы)
1. docs/dynamic/TZ_STRAYED_A6.md — проверяемое ТЗ.
2. docs/dynamic/STRAYED_RUNBOOK.md — ТОЛЬКО §A6.
3. docs/ref-exp.md — ТОЛЬКО «### E-38c» (если есть) и «### E-38».
4. results/exp38c_degeneracy_preflight.json — published E-38c (min_ratio_t,
   fraction_well_separated, outcomes).
5. results/_audit_checks/null_registry.json — ТОЛЬКО N4_degeneracy_min_ratio_t.
6. experiments/e31_40/exp38c_degeneracy_preflight.py — old-гейт (формулы,
   маска 0/0, агрегация, pre-registered outcomes).
7. experiments/_audit_checks/audit_checks.py — ТОЛЬКО c5_degeneracy_noise
   (протокол N4: n_draws/n_dist/n_sim, ресемплинг 64×32, медиана/min).
8. experiments/e31_40/_e38_cache.py — только шапка/интерфейс load_layer.

НЕ читать: .trackio, git log, /data, /tmp, docs/dynamic/*REVIEW*.md, другие
results/*.

## Чек-лист
1. **Целостность vs runbook §A6**: шаги (синтетика с зазором ≥ε ⇒
   well_separated=True; новый гейт через σ_j²−σ_{j+1}² нормированный на
   локальную плотность; старый гейт рядом в артефакте) + приёмка (контроль
   на синтетике; на реальных данных вердикт воспроизведён или расхождение
   объявлено) + N4-сравнение.
2. **Формула нового гейта**: g_j = (σ_j²−σ_{j+1}²)/(σ_j²+σ_{j+1}²) —
   (a) инвариантна к глобальному масштабу (как old)? (b) «локальная
   плотность» = σ_j²+σ_{j+1}² — осмысленная нормировка (не деление на 0,
   диапазон [0,1))? (c) min_j — согласовано с old (gap_min)? (d) маска
   0/0 → 0.0 — конвенция E-38c (максимальное вырождение)? (e) тот же EPS
   (0.01) и sweep — корректно (единая константа) или нужен отдельный порог
   (аргументация)?
3. **Синтетика S1/S2/S3**: (S1) 0.9^j → g_j = 0.0526 (пересчитать);
   old: 0.1·0.9^15 = 0.0206 — проверено; (S2) равные → оба False;
   (S3) [1000, 1, 0.5, …] → old: 0.5/1000 = 5e-4 → False; local: min g_j =
   0.333 → True — все расчёты верны; S3 действительно дискриминирует
   (не degenerate-случай, где оба ложны).
4. **G1 REPRO**: published-значения min_ratio_t (6 слоёв) — сверить с JSON
   (точность!); tol 1e-4; fraction_well_separated = 0.0 (все eps) — сверить.
5. **G3 NULL**: N4-значения (null_value 0.18577283430302605, q01
   0.15122055209564986, …) — сверить с реестром; протокол зеркала N4_local
   (n_draws=200, n_dist=4096, n_sim=2000, seed 42, ресемплинг 64×32,
   медиана по докам, min по t) — идентичен audit_checks C5? (сверить
   функцию).
6. **Вердикты**: 4 pre-registered исхода E-38c применены к old И local
   независимо; оба опубликованы; old = published (near_degeneracy) или
   расхождение объявлено; machine versioned (machine + subrevision).
7. **Стоп-условия/протокол**: run_one.sh; trackio; self-audit; смоук
   (1 слой, 4 дока, НЕ гейт); порядок.
8. **Формат артефакта**: полнота (params/synthetic/layers/nulls/verdicts/
   meta/verdict), allow_nan, sources (6 кэшей + 5 файлов).
9. **Свободные наблюдения**: что-то противоречитTZ самому себе или
   фактам.

## Формат
Файл: docs/dynamic/TZ_STRAYED_A6_REVIEW.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-9: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: TZ_A6_REVIEW_DONE

Маркер — в конце вывода И в файле.
