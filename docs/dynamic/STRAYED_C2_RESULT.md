# STRAYED C2 — результат: E-37, базис и покрытие + пересчёт 0.626/0.025 + указатели

- Скрипт: `experiments/_audit_checks/c2_basis_coverage.py` (sha256 `57ea2abe796d133e015e07598e95cc4962e7257dcfa7d3b15025ac48dedc1cad`), git head `d75f453e1e2c1b504b643924931a41c92d50dbd8`.
- Машина: `exp37_basis_coverage` r1 (disk-only; без forward; без trackio по прецеденту TZ S2 §10).

## 1. Базис × покрытие

| артефакт | базис | кэш | слои (n) | alive_frac (excluded) per слой | n_bytes |
|---|---|---|---|---|---|
| freq (exp37r) | U128-freq | exp27b | 6 | L12: 0.345 (0.655), L18: 0.345 (0.655), L19: 0.806 (0.194), L22: 0.345 (0.655), L23: 0.345 (0.655), L6: 0.345 (0.655) | 12143 |
| positional (exp37_exp27c) | U128-pos | exp27c | 4 | L19: 0.810 (0.190), L22: 0.810 (0.190), L23: 0.810 (0.190), L6: 0.810 (0.190) | 8117 |

- **positional — только 4 слоя** (нет L12/L18) — неполный артефакт (зафиксировано).
- **L19-freq** (M3): `excluded_frac == peaked_only_frac = 0.194091796875` — исключение только peaked, без sentinel (нет P128_RAW в кэше) — 0.806 не «из ниоткуда» (карточка E-37).
- Доказательство «exp37r = freq-прогон» (N1): ref-exp:1007 «(B, freq)» + audit волны 8 (strayeds:1538–1540 «на нём стоят числа карточки») + идентичность медиан align_Kp_perP/fixP A1/A1r на всех 6 слоях при разных random-p null-ах.

## 2. Пересчёт 0.626/0.025 (L22, из A1)

- real: `align_Kp_perP.med` = **0.025017503648996353** (round3 = 0.025 ✓)
- random p: `null_align_Kp_rndp.med` = **0.6262947767972946** (round3 = 0.626 ✓)
- Семантика: это **косинусы** (align_Kp = |⟨u₁(K), p_t⟩|), НЕ «доля убитого». «98.7 %» — артефактное число, в артефактах отсутствует (audit волны 8).
- Источник: A1 (без r). exp37r_A1 даёт rnd = 0.6286... (round3 0.629) — assert ловит путаницу источников.

## 3. Аудит указателей (точные строки — заказчик правит сам)

| файл:строка | статус | предлагаемый фикс |
|---|---|---|
| `docs/ref-exp.md:1002` | ok | — |
| `docs/ref-exp.md:1007` | broken | Фраза «Указатель прежней редакции `exp37_B_ug_attribution.json` **файла не имеет** (снято аудитом волны 8)» — файл не существует; фикс: убрать фразу (строка уже помечена «снято») или заменить на указание на фактические артефакты exp37r_/exp37_exp27c_ (они уже перечислены в той же строке). |
| `docs/ref-exp.md:3005` | ok | — |
| `docs/strayed_experiments.md:1529` | ok | — |
| `docs/strayed_experiments.md:1539` | ok | — |
| `docs/strayed_experiments.md:1582` | ok | — |
| `experiments/e31_40/exp37_p_sensitivity.py:26` | broken | docstring: `.venv/bin/python experiments/exp37_p_sensitivity.py --selfcheck` → `experiments/e31_40/exp37_p_sensitivity.py`. |
| `experiments/e31_40/exp37_p_sensitivity.py:27` | broken | docstring: `.venv/bin/python experiments/exp37_p_sensitivity.py` → `experiments/e31_40/exp37_p_sensitivity.py`. |
| `experiments/e31_40/exp37_p_sensitivity.py:4` | historical | docstring: «ТЗ: docs/Exp37.md» — файла не существует; убрать или заменить на фактическое расположение ТЗ. |
| `experiments/e31_40/exp37_p_sensitivity.py:667` | historical | historical — фикс не обязателен (комментарий прошлой редакции); опционально: обновить путь на `exp37{prefix}_B_ug_attribution.json`. |
| `experiments/e31_40/exp39_supp_three_objects.py:64` | broken | комментарий: `experiments/exp37_p_sensitivity.py:45` → `experiments/e31_40/exp37_p_sensitivity.py:45`. |
| `experiments/e31_40/exp39_supp_three_objects.py:70` | broken | комментарий: `exp37_p_sensitivity.py:248` → `experiments/e31_40/exp37_p_sensitivity.py:248`. |
| `results/exp37_p_sensitivity.md:3` | broken | **Код:** `experiments/exp37_p_sensitivity.py` → `experiments/e31_40/exp37_p_sensitivity.py` (файл в корне не существует); **ТЗ:** `docs/Exp37.md` — файл не существует (убрать или заменить на фактическое расположение ТЗ). Два битых указателя на одной строке. |

**В md:3 (`results/exp37_p_sensitivity.md`) два битых указателя на одной строке** (M4): код-путь `experiments/exp37_p_sensitivity.py` И путь ТЗ `docs/Exp37.md` — починка только код-пути оставит второй.

## 4. Вопрос заказчику: git add -f

Два B-артефакта не в git (`.gitignore`: `results/*.json`):
  - `results/exp37r_B_ug_attribution.json` (12143 B)
  - `results/exp37_exp27c_B_ug_attribution.json` (8117 B)
Выполнить `git add -f` для них (по 8–12 КБ, порог git-артефактов 10 MB не нарушен)? **C2 ничего не ставил в staged** (`git status` — в провенансе).

## 5. Провенанс

staged-изменений от C2: нет (проверено до и после)
untracked (свои):
  ?? docs/dynamic/STRAYED_C2_RESULT.md
  ?? experiments/_audit_checks/c2_basis_coverage.py
артефакт `results/exp37_basis_coverage.json`: gitignored (results/*.json — артефакт не в git)

Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`, `docs/strayed_experiments_TZ.md`) не тронут (только чтение).

C2_DONE
