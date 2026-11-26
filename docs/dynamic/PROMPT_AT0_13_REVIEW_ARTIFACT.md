# ПРОМПТ: внешнее ревью артефакта AT0_13 (динамика собственного пути, lag-1)

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism. Только чтение/grep/
python ≤ 60 с на команду; forward модели НЕ делать; ничего не менять.

## Ревьюируемые

- `results/_audit_checks/at0_13_own_path.json` (артефакт, статус ok)
- ТЗ: `docs/dynamic/TZ_AT0_13_own_path.md` (sha256 первых 16 hex — проверь сам)
- Скрипт: `experiments/_audit_checks/at0_13_own_path.py`
- Стор AT0_12: `results/_audit_checks/store/at0_12_gen/gen_hs.npz`; источник
  `results/_audit_checks/at0_12_generation.json` (`store.sha256`, `fidelity.per_doc`)
- Пул: `data/pool_exp27b_20261006.json`; эталон отпечатков:
  `results/_audit_checks/at0_11f_math_answer.json` → `controls.c1_pool.pool_fp`
- Провенанс мотивации: `results/_audit_checks/at0_13_probe_fidelity.json`

## Проверки — ровно 8

1. **Провенанс:** `status ok`, `marker AT0_13_DONE`, `machine at0_13` / `machine_subrevision
   r1`, `script_sha256` = sha скрипта, `prereg.sha256` = sha `TZ_AT0_13_own_path.md`, JSON без
   NaN/Inf, все значения — нативные скаляры.
2. **Гейты 6/6:** c1_pool (отпечатки первых 16 токенов совпадают с `controls.c1_pool.pool_fp`
   AT0_11f + `sources.pool.sha256`), c2_store (sha256 npz = `store.sha256` AT0_12),
   c3_provenance (1e-4), c4_null_scale (ratio по слоям ∈ [0.75,1.30]), c5_identity
   (max|Δlag1| на общем участке math:0 ≤ 0.01; `rel_hs_diff` ~1e-6), c6_determinism.
   Приведи числа из артефакта.
3. **Пересчёт Δ̄(L23):** независимо пересчитай по `per_doc["23"]` (8 доков, поля `lag1_own`,
   `lag1_hum`) среднее D и число положительных. Совпадает с `blocks.D_table["23"]`
   (`D_mean`, `n_D_pos`)?
4. **Нуль и p:** перебери все 2^8 знаковых векторов от D(L23) сам и сверь
   `null_mean_sd`, `null_mean_p99_abs`, `exact_two_sided_p` (ожидается ≈0.1797 при пороге
   «≥ |Δ̄|») и `sd_theory_signflip` (`sqrt(ΣD²)/n`). Совпадает?
5. **Вердикт по правилу:** `margin = max(p99_abs, 0.05)`; при `D_mean = +0.0351` и margin
   0.05 правило даёт NO_DIFF — совпадает с `verdict`? Проверь, что маргин НЕ подгонялся
   (в ТЗ §3 зафиксирован `0.05` ДО прогона; сравни sha ТЗ из ревью-файла
   `docs/dynamic/AT0_13_REVIEW_TZ.md` и текущий — правки были до прогона, это заявлено).
6. **Честность вывода:** в ТЗ §6 предупреждено о конфаундере дегенерации; в артефакте
   `secondary.corr_D_L23_vs_rep_ratio` = +0.638 и `corr_D_L23_vs_fidelity` = −0.305 при n=8
   (только отчёт). Не выдаёт ли артефакт/доки этот сдвиг за «путь»? Для сравнения: мой
   собственный 2-доковый проб (math:0, math:5) давал +0.09…+0.12 — проверь, что в доке
   (`docs/AT0_13_own_path.md`, если уже написан) этот проб помечен как выборочный, а
   вердикт — NO_DIFF по 8 докам.
7. **Стор/данные не тронуты:** sha256 `gen_hs.npz` совпадает с AT0_12; `hs_g` использован
   как есть (проверь, что скрипт не перезаписывает стор и не делает `allow_pickle=True`).
8. **Мотивация проверяема:** `at0_13_probe_fidelity.json` содержит 6 строк (wiki/chat/code ×
   2), `max_fidelity` 5, и его `script_sha256` соответствует
   `experiments/_audit_checks/at0_13_probe_fidelity.py`.

## Формат (жёстко)

Не более 18 строк:
`1..8. <OK|FAIL> <одна фраза + число>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_13_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
