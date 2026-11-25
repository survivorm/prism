# ПРОМПТ: внешнее ревью артефакта AT0_11c r3 (disk-only re-derive)

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; тяжёлых прогонов/forward — не делать; ничего не менять.

## Ревьюируемые (sha256[:16] — проверь и запиши)

- `results/_audit_checks/at0_11c_attention_r3.json` (артефакт r3)
- ТЗ: `docs/dynamic/TZ_AT0_11c_R3_REDERIVE.md` (sha 9185c4e5a3ab2540)
- Скрипт: `experiments/_audit_checks/at0_11c_r3_rederive.py`
- Артефакт-основа: `results/_audit_checks/at0_11c_audit_reanalysis.json` (dc68d56854b0521d)
- Пре-артефакт r2: `results/_audit_checks/at0_11c_attention.json` (2c51427418995ffa)
- Аудит: `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` (§6 D5, §7 D6, D1)

## Проверки — ровно 6 (по одной строке на каждую)

1. **Провенанс:** `controls.c1_reanalysis.rean_sha256` = dc68d56854b0521d и rean_sha_ok=True;
   `controls.c2_r2.prev_sha256` = 2c51427418995ffa и prev_sha_ok=True; rean status/nd/B/layers
   = ok/32/200/[3,7,11,15,19,23]. Сверь оба sha с фактическими файлами (числа).
2. **Вердикты по правилам (не ожиданиям):** примени правила ТЗ §2 к числам артефакта (F23):
   A (R_end_mean>1 И trend>0 И |z|>=3), B (|rho|>p99 И p_correct<0.05), C (Hnorm<0 И
   recency>0, |z|>=3). Покажи подстановку и полученный вердикт. Совпадает с `verdicts`
   артефакта? (Ожидание: ANCHOR_GROWTH/LOCALITY_TREND/CONCENTRATING.)
3. **Числа = реанализу:** пересчитай/сверь 4 числа артефакта с reanalysis (F23):
   A R_end_mean (1.865) и trend (0.16827); B rho (−0.406044) и p99 (0.037557); C Hnorm
   (−0.39959) и recency (0.858844). Совпадают с `at0_11c_audit_reanalysis.json`?
4. **published_prev и дельта:** `published_prev` = {r2, sha 2c51427418995ffa, verdicts
   {NO_ANCHOR_END, LOCALITY_TREND, STATIONARY_ENTROPY}} — сверь sha и verdicts с r2-
   артефактом; `verdicts_delta` prev совпадает с published_prev.verdicts; все 3 старых
   вердикта сохранены (правило 10).
5. **Честность наблюдаемых/границ:** `note` указывает disk-only из reanalysis + per-doc стор
   = follow-up (forward, не часть прогона); правила используют правильные наблюдаемые
   (A: R(p)=A_start·(p+1); C: H_norm + recency) — сверь с `rule`-строками и §1 ТЗ;
   `trackio.ok=false` (ImportError httpx).
6. **Целостность:** `status: ok`, маркер `AT0_11C_R3_DONE`, `nd=32`, `B=200`,
   `fa_layers` 6, JSON без NaN (grep), `prereg.sha256` = 9185c4e5a3ab2540,
   `script_sha256` совпадает с фактическим скриптом; per_layer A и C по 6 слоёв.

## Формат (жёстко)

Не более 16 строк:
`1..6. <OK|FAIL> <одна фраза + число/показание>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_11C_R3_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
