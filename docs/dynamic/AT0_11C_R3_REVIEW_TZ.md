# Внешнее ревью ТЗ: AT0_11c r3 (disk-only re-derive из reanalysis)

Промпт: docs/dynamic/PROMPT_AT0_11c_R3_REVIEW_TZ.md (sha b777ee42b1bc84ec)
ТЗ r3: docs/dynamic/TZ_AT0_11c_R3_REDERIVE.md (sha 9185c4e5a3ab2540)

## Раунд 1 (ИТОГ_TZ: PASS, FIX: нет)
```


1. OK — все величины правил §2 присутствуют в reanalysis `blocks`: F23_A_R_trend (obs_pooled 0.16827, z 12.01, R_end_mean 1.865, R_end_gt1 23), F23_B_rho_Aprev (ρ −0.406044, p99_abs 0.037557, p_correct 0.0), F23_C_Hnorm_trend (−0.39959, z −25.72), F23_D_recency_trend (0.858844, z 56.7).
2. OK — A: 1.865>1 И 0.16827>0 И |12.01|≥3 → ANCHOR_GROWTH; B: 0.406044>0.037557 И p 0.0<0.05 → LOCALITY_TREND; C: −0.39959<0 (|−25.72|≥3) И 0.858844>0 (|56.7|≥3) → CONCENTRATING; все 3 совпадают с ожидаемым в ТЗ.
3. OK — sha256 dc68d56854b0521d / 2c51427418995ffa совпадают с фактическими файлами; verdicts r2 {A:NO_ANCHOR_END, B:LOCALITY_TREND, C:STATIONARY_ENTROPY} = at0_11c_attention.json; nd=32, B=200, layers [3,7,11,15,19,23], r2 machine_subrevision=r2.
4. OK — §1: R(p)=A_start·(p+1) (скрипт L258, аудит §6 D5), C: H_full/ln(p+1) + Rl=A_last·(p+1)/min(p+1,8) (L276–292, аудит §7 D6) — правильные наблюдаемые, не сырой C_start / H на 8 ключах.
5. OK — заданы путь скрипта, команда run_one.sh, лог, SMOKE-гейт, путь/поля/маркер артефакта, имена блоков/полей, F23, trackio-имя; остаётся угадывать лишь: топ-уровневый ключ `blocks` реанализа и соответствие полей z_hnorm/z_rec полю `z` блоков (разрешается §1).
6. OK — §0: «Ноль forward в r3… per-doc стор — отдельный follow-up… НЕ часть этого disk-only прогона»; §2: «вердикт обязан вытекать из чисел… если числа дают другой вердикт — публикуется тот», альтернативы NO_ANCHOR_GROWTH/STATIONARY_LOCALITY/STATIONARY_ENTROPY прописаны.
ИТОГ_TZ: PASS
FIX: нет
AT0_11C_R3_TZ_REVIEW_DONE
SUBAGENT_RC=0
```
