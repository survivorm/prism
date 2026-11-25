# ПРОМПТ: внешнее ревью артефакта AT0_11b r3 (out-of-doc gap₁₂)

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; тяжёлых прогонов/forward — не делать; ничего не менять.

## Ревьюируемые (sha256[:16] — проверь и запиши)

- `results/_audit_checks/at0_11b_tuned_lens_r3.json` (артефакт r3)
- ТЗ: `docs/dynamic/TZ_AT0_11b_R3_OUTOFDOC.md` (sha 2e1a82fe600297de)
- Скрипт: `experiments/_audit_checks/at0_11b_r3_outofdoc.py`
- Пре-рег: `docs/dynamic/TZ_AT0_11b_tuned_lens.md` (правила A/B)
- Пре-артефакт: `results/_audit_checks/at0_11b_tuned_lens.json` (r2, sha 7694ab2433c74c40)
- Аудит: `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` (§5 D4, §11)

## Проверки — ровно 6 (по одной строке на каждую)

1. **Провенанс:** `controls.c3_provenance` — все ключи ≤ tol (1e-4), `c3_provenance_max`
   согласуется; `rank_in` и `rank_o2d` = 1024 для всех 6 слоёв; `c1_pool` True,
   `c2_pipeline_maxdiff` ≤ 1e-5. Пересчитай сам 3 любых diff из `c3_provenance` и r2-
   артефакта (числа, не слова).
2. **Вердикты по правилам (не ожиданиям):** block_A — PROBE_MONOTONE только если ВСЕ 5
   `diffs_o2d` > 0 (проверь по `CEp_o2d_curve`); block_B — PROBE_BETTER только если
   `gap_12_o2d > 0.2`. Убедись, что вердикты вытекают из r3-чисел (gap_12_o2d, curve),
   а не из ожидаемых в ТЗ.
3. **published_prev и дельта:** `published_prev` = {r2, sha 7694ab2433c74c40,
   verdicts {A:PROBE_DEPTH, B:PROBE_BETTER}} — сверь sha с фактическим r2-артефактом;
   `verdicts_delta` prev совпадает с published_prev.verdicts. Оба старых вердикта сохранены
   (правило 10 AGENTS.md).
4. **gap_o2d определён и честен:** `gap_o2d(12) = raw_o2d(12) − CEp_o2d(12)` (без фитa
   raw vs tuned fit-28); raw_o2d и CEp_o2d — средние по тем же 4 holdout
   (wiki:0/math:0/code:0/chat:0). Проверь арифметику gap_o2d по 3 слоям из полей
   `raw_o2d`, `CEp_o2d`, `gap_o2d`. Убедись, что gap_12_o2d НЕ равен in-sample 9.0568
   (иначе — перепутали базы).
5. **Честность гейтов/кавты:** `controls.gates` все True; `caveats` указывает out-of-doc
   (fit 28 / тест 4, тот же holdout что r2); `trackio.ok` отражает факт (false, ImportError
   httpx); store (`store/at0_11b_r3/series.npz`) существует, `store_sha256` совпадает с
   фактическим sha, размер мал.
6. **Целостность:** `status: ok`, маркер `AT0_11B_R3_DONE`, `n_docs=32`, `S=128`,
   `seed=3`, `layers` 6, JSON без NaN (grep), `prereg.sha256` = 2e1a82fe600297de,
   `script_sha256` совпадает с фактическим скриптом.

## Формат (жёстко)

Не более 16 строк:
`1..6. <OK|FAIL> <одна фраза + число/показание>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_11B_R3_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
