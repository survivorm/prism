# Внешнее ревью АРТЕФАКТА AT0_13

Промпт: docs/dynamic/PROMPT_AT0_13_REVIEW_ARTIFACT.md
Артефакт: results/_audit_checks/at0_13_own_path.json (sha256 a30c9235f7f819d2)
Скрипт: experiments/_audit_checks/at0_13_own_path.py (sha256 155cc1ad64f0310b)
ТЗ: docs/dynamic/TZ_AT0_13_own_path.md (sha256 dc1894883bab64d1)

```


Все 8 проверок выполнены. Итоги сверки:

1..8. **OK** — все пункты подтверждены числами:
1. **OK** Провенанс: `status ok`, маркер `AT0_13_DONE`, `machine at0_13/r1`, `script_sha256` `155cc1ad…` = sha скрипта на диске, `prereg.sha256` `dc189488…` = sha ТЗ, 0 non-finite/0 non-native значений.
2. **OK** Гейты 6/6: c1 8/8 fp = `pool_fp` AT0_11f + pool sha `b7e68598…`; c2 sha npz `5d47abd9…` = `store.sha256` AT0_12; c3 `1.5259e-05` ≤ 1e-4; c4 ratio `1.00196` на всех 6 слоях ∈ [0.75,1.30]; c5 `max|Δlag1| = 3.47e-08` ≤ 0.01, `rel_hs_diff = 1.43e-06`; c6 `true`.
3. **OK** Пересчёт из `per_doc["23"]`: D_mean = `0.03512864865762097`, n_D_pos = 5 — точное совпадение с `D_table["23"]`; поле `D = lag1_own − lag1_hum` сходится на всех 8 доках.
4. **OK** Перебор 2^8: `null_mean_sd = 0.024395532443764325`, `p99_abs = 0.0415820128075394`, p = 46/256 = `0.1796875` (≈0.1797), `sd_theory = 0.024347838297571717` — всё точно совпадает.
5. **OK** margin = max(0.0416, 0.05) = 0.05; D_mean 0.0351 < 0.05 ⇒ NO_DIFF; `AT0_13_REVIEW_TZ.md` фиксирует до-ревизии sha `6b0ca155…` и после `dc1894883bab64d1` (= текущий файл), в шапке ТЗ правки заявлены как «ПОСЛЕ ревью и ДО прогона» — подгонки нет.
6. **OK** `docs/AT0_13_own_path.md` помечает 2-доковый проб (math:0/math:5, +0.09…+0.12) как «на 8 доках не воспроизводится; держится на двух самых дегенеративных» (math:4 +0.158/rep 0.968, math:5 +0.108/0.746); вердикт NO_DIFF по 8 докам; корреляции +0.638/−0.305 — report-only.
7. **OK** `gen_hs.npz` sha `5d47abd9…` = AT0_12; скрипт только `np.load(STORE)` (без `allow_pickle`), в стор не пишет.
8. **OK** `at0_13_probe_fidelity.json`: 6 строк (wiki/chat/code ×2), `max_fidelity = 5`, `script_sha256` `80c0596f…` = sha `at0_13_probe_fidelity.py`.

ИТОГ_ART: PASS
FIX: нет
AT0_13_ART_REVIEW_DONE
SUBAGENT_RC=0
```
