# ПРОМПТ: внешнее ревью артефакта AT0_12 r2 (генерация, «путь решения»)

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; **forward модели НЕ делать** (прогон уже
на диске); ничего не менять.

## Ревьюируемые (sha256[:16] — проверь)

- `results/_audit_checks/at0_12_generation.json` (артефакт r2, статус ok)
- ТЗ r2: `docs/dynamic/TZ_AT0_12_generation_r2.md`; ТЗ r1: `docs/dynamic/TZ_AT0_12_generation.md`
- Скрипт: `experiments/_audit_checks/at0_12_generation.py`
- Стор: `results/_audit_checks/store/at0_12_gen/gen_hs.npz` (25 MB, gitignored)
- Аборт r1: `results/_audit_checks/at0_12_generation_abort_r1.json`
- Эталон: `results/_audit_checks/at0_11f_math_answer.json` (`block_C.per_layer`)
- Данные: `data/pool_exp27b_20261006.json` (`input_ids["math"]`)

## Проверки — ровно 8 (по одной строке на каждую)

1. **Провенанс/целостность:** `status: ok`, `marker AT0_12_DONE`, `machine at0_12` /
   `machine_subrevision r2`, `script_sha256` = фактическому sha скрипта, `prereg.sha256` =
   sha `TZ_AT0_12_generation_r2.md`, `prereg.r1.sha256` = sha `TZ_AT0_12_generation.md`,
   `prev_abort.md5_16` = md5 первых 16 hex `at0_12_generation_abort_r1.json`, JSON без
   NaN/Infinity (структурно), все значения — нативные скаляры.
2. **Гейты 5/5:** c1_pool, c2_structure, c3_provenance_identity, c4_null_scale,
   c5_determinism = true. C3a (hs[24]@Eᵀ vs logits) 1.526e-05 ≤ 1e-4; C3c (тождество на
   W_match) 1.001e-05 ≤ 1e-4; C3b1 (Δ-инвариант) 4.775e-04 ≤ 1e-3; C3b2 (legacy-метод
   AT0_11f) 4.097e-05 ≤ 1e-4. C4 ratio по слоям 0.89–1.06 ∈ [0.75,1.30]. Покажи числа из
   артефакта (не из этого промпта).
3. **Вердикт A по правилу:** `Δ(L23; W_post)` = 14.897 (n=967), `margin = max(p99 1.318,
   0.05)` = 1.318, z = 27.89 ⇒ PATH_LOSES = `verdicts.A`? Пересчитай margin из артефакта и
   сверь знак/порог.
4. **Вердикт B по правилу:** `rho_pooled` = 0.5894, `z` = 2.821, `n_match_positions` = 49,
   `n_rho_docs` = 5. По ТЗ r1 §5: CE_RISES требует `rho > 0` И `|z| ≥ 3`; 2.821 < 3 ⇒
   CE_FLAT = `verdicts.B`? Проверь, что правило применимо (n_rho_docs ≥ 2 и
   n_match ≥ 16) и что z не пересчитан задним числом (сверь `null_mean_sd` 0.2066 и
   `(rho − null_mean_mean)/null_mean_sd`).
5. **Вердикт C по правилу:** early = слои < 23 с `Δ(L) > margin(L)`; из чисел
   (L6 0.0265 / L12 0.0361 / L18 0.3561 / L19 0.5187 / L22 0.9656; margin 0.05/0.05/0.05/
   0.05/0.0787) какие слои проходят? Совпадает с `early_layers` [18,19,22] и с DRIFT_EARLY?
6. **Стор корректен:** `gen_hs.npz` грузится `np.load` БЕЗ `allow_pickle`, формы
   `hs_g (8,127,6,1024) f32`, `CE_g/CE_t (6,8,127)`, `gen_ids (8,127)`, `docs` — unicode
   `<U6`, нет NaN/Inf; sha256 файла = `store.sha256` в артефакте; файл gitignored
   (`git check-ignore`).
7. **Честность находок:** (а) `fidelity` (median 0.0354, d_first median 4.5) — это ФАКТ
   прогона, не вывод; (б) precision-note про AT0_11f (f32 logaddexp → смещение) есть в
   артефакте (`c3_provenance_identity.note` + `offset_accurate_minus_legacy`) и в ТЗ r2 §1,
   при этом вердикты AT0_11f НЕ пересчитаны; (в) B=CE_FLAT при z=2.82 — правило соблюдено,
   ограничение мощности зафиксировано (n=49 позиций / 5 доков)? Найди переобещания.
8. **Согласованность доков (если уже обновлены) или их отсутствие:** `AT0_11_WHERE_NEXT.md`
   §6 — если содержит вердикты AT0_12, числа должны совпадать с артефактом; если ещё не
   обновлён — отметь `UNVERIFIED` (это не FAIL, доки пишутся после ревью).

## Формат (жёстко)

Не более 20 строк:
`1..8. <OK|FAIL> <одна фраза + число>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_12_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
