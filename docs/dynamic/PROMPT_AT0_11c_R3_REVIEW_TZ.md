# ПРОМПТ: внешнее ревью ТЗ AT0_11c r3 (disk-only re-derive из reanalysis)

Ты — внешний ревьюер ТЕХЗАДАНИЯ (пре-регистрации). Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; тяжёлых прогонов не делать; ничего не менять.

## Ревьюируемые (sha256[:16] — проверь и запиши)

- `docs/dynamic/TZ_AT0_11c_R3_REDERIVE.md` (ТЗ ревизии r3)
- Пре-рег оригинала: `docs/dynamic/TZ_AT0_11c_attention.md` (правила A/B/C, F23)
- Аудит: `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` (§6 D5, §7 D6, D1)
- Артефакт-основа: `results/_audit_checks/at0_11c_audit_reanalysis.json` (sha dc68d56854b0521d)
- Пре-артефакт r2: `results/_audit_checks/at0_11c_attention.json` (sha 2c51427418995ffa)
- Скрипт реанализа: `experiments/_audit_checks/audit_at0_11c_observables.py` (что он считал)

## Проверки — ровно 6 (по одной строке на каждую)

1. **Disk-only корректен:** ТЗ утверждает «ноль forward, читает reanalysis + r2». Проверь,
   что ВСЕ величины, используемые в правилах §2, реально есть в
   `at0_11c_audit_reanalysis.json` (блоки F23_A_R_trend / F23_B_rho_Aprev / F23_C_Hnorm_trend /
   F23_D_recency_trend с нужными полями). Ответь OK/FAIL + где.
2. **Правила A/B/C вытекают из чисел (не ожиданий):** примени правила §2 к числам реанализа
   (F23): A (R_end_mean>1 И trend>0 И |z|>=3), B (|rho|>p99 И p<0.05), C (Hnorm<0 И recency>0,
   |z|>=3). Для каждого блока покажи подстановку чисел и получившийся вердикт. Совпадает ли
   с ожидаемым в ТЗ (ANCHOR_GROWTH/LOCALITY_TREND/CONCENTRATING)? OK/FAIL + расхождение.
3. **Провенанс C1/C2:** sha reanalysis (dc68d56854b0521d) и r2 (2c51427418995ffa) совпадают
   с фактическими файлами; verdicts r2 = {NO_ANCHOR_END, LOCALITY_TREND, STATIONARY_ENTROPY}
   сверь с `at0_11c_attention.json`; nd=32, B=200, layers [3,7,11,15,19,23] — сверь.
4. **Честность наблюдаемых:** подтверди, что §1 использует ПРАВИЛЬНЫЕ наблюдаемые аудита
   (A: R(p)=A_start·(p+1), не сырой C_start; C: H_norm + recency, не H на 8 ключах) и что
   это соответствует §6/§7 аудита. Ответь OK/FAIL + где.
5. **Исполняемость без догадок:** можно ли по ТЗ написать disk-only скрипт без допущений
   (пути, имена блоков/полей, F23, формат артефакта, smoke, run_one.sh)? Перечисли, что
   осталось бы угадывать. OK/FAIL + список.
6. **Честность границ:** ТЗ явно говорит, что per-doc стор (forward) НЕ часть этого прогона
   (открытый вопрос #3 = follow-up), и что вердикт обязан вытекать из чисел (альтернативы
   NO_ANCHOR_GROWTH/STATIONARY_* прописаны)? Ответь OK/FAIL + где.

## Формат (жёстко)

Не более 14 строк:
`1..6. <OK|FAIL> <одна фраза + число/показание>`
`ИТОГ_TZ: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_11C_R3_TZ_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
