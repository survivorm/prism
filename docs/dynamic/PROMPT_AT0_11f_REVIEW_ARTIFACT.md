# ПРОМПТ: внешнее ревью артефакта AT0_11f (math: CE по окнам условие→решение)

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; forward НЕ делать (прогон уже на диске);
ничего не менять.

## Ревьюируемые (sha256[:16] — проверь и запиши)

- `results/_audit_checks/at0_11f_math_answer.json` (артефакт, sha 49431932b68dbe41)
- ТЗ: `docs/dynamic/TZ_AT0_11f_math_answer.md`
- Скрипт: `experiments/_audit_checks/at0_11f_math_answer.py`
- Пул: `data/pool_exp27b_20261006.json`

## Проверки — ровно 6 (по одной строке на каждую)

1. **Провенанс/целостность:** `status: ok`, маркер `AT0_11F_DONE`, `nd=8`, `B=200`,
   `S=256`, `fa_layers [6,12,18,19,22,23]`, `windows {condition:[0,128], solution:[128,255]}`,
   `script_sha256` совпадает с фактическим скриптом, `prereg.sha256` совпадает с ТЗ, JSON
   без NaN (grep). Покажи числа.
2. **Гейты (все 4):** `controls.gates` все True. C3: raw lens L23 == logits модели
   max|diff| ≤ 1e-4 (покажи число). C5: ratios ~ √8 (покажи). C1 pool_fp (8 md5), C2
   (finite, min_ce>=0, dims).
3. **Вердикт A по правилам:** `block_A.delta_L23` (0.7524) > `null_mean_p99_abs_L23`
   (0.2032) → SOLUTION_EASIER? Переучти на числах артефакта. Совпадает с `verdicts.
   A_solution`? z_L23 = 9.36.
4. **Вердикт B по правилам (НАПРАВЛЕНИЕ):** правило «EARLY_AVAILABLE если ∃ L<L23 с
   z(L)>1; отрицательный z НЕ считается». На числах артефакта (early z: L6 -2.93, L12
   -8.61, L18 -0.06, L19 +5.67, L22 +6.39): какие слои z>1 (ожид. L19, L22)? Вердикт
   EARLY_AVAILABLE? Совпадает с `verdicts.B_depth` и `early_positive_z_layers`? Убедись,
   что отрицательные z (L6/L12) НЕ зачтены как «доступ».
5. **Числа согласованы:** per-layer Δ (block_C) = CE_cond − CE_sol (пересчитай для 2
   слоёв, напр. L19: 11.9798−11.9158=0.064; L23: 1.4843−0.7319=0.752). Совпадает с
   block_A/block_B delta? CE_sol(L23)=0.732 < CE_cond(L23)=1.484 (решение увереннее)?
6. **Честность границ:** `note` говорит: a priori окна (без парсинга), raw lens (как
   AT0_11/11b), L23 = выход модели (C3), 8 math-доков по 256; `trackio.ok=false`
   (ImportError httpx); это НОВЫЙ эксперимент (AT0_10/11-аудит не тронут). OK/FAIL + где.

## Формат (жёстко)

Не более 16 строк:
`1..6. <OK|FAIL> <одна фраза + число/показание>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_11F_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
