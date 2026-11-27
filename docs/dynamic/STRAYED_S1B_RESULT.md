# STRAYED S1B — результат: жив ли весовой путь `jacobian_gap`

- Скрипт: `experiments/_audit_checks/s1b_weight_path.py` (sha256 `6e9e39b75cf961669bac7d0430b528b059234afe843be956f9c14ed87f9486c8`), git head `d15dbd0500e928432296f390c65d6d055df44edb`, seed 0, n_boot 2000.
- Данные: 3 кэша (L18 jc_a, L19 jc_b, L23 jc_b), 4096 позиций × K=128, 32 документов; E_L=E_S=E (одна модель, кросс-слойные пары).
- identity: ‖P−I‖_max = 4.860e-14 (< 1e-9, passed=true); crosscheck: n=8, max |gap_fast − gap_official| = 5.861e-07 (< 1e-5).

## Вердикт: **weight_path_dead**, signal_present = **True**

Правило: alive ⟺ delta≥3·se для shuffled_probs И shuffled_tokens в каждом базисе (все 4); односторонне (только increase) — пре-регистрированное правило runbook, не изменено

Машина: `s1b_weight_path` r2 (script sha `6e9e39b75cf961669bac7d0430b528b059234afe843be956f9c14ed87f9486c8`). r1 (первый прогон, sha `d519696f…`) заархивирован: `results/_audit_checks/s1b_weight_path_r1.json` — тот же вердикт; r2 = правки внешнего ревью (MINOR-1: doc-бутстрап с кратностью — se_doc/t_doc изменились; NIT-2/NIT-3 — контролируемый STOP и константы; численные ветки не тронуты).

### 8 arm-чисел (средний gap per плечо/bазис)

| базис | arm | gap (mean) |
|---|---|---|
| jc_a (L18→L19) | baseline | 0.084330 |
| jc_a (L18→L19) | shuffled_probs | 0.068779 |
| jc_a (L18→L19) | shuffled_tokens | 0.886037 |
| jc_a (L18→L19) | both | 0.084330 |
| jc_b (L23→L18) | baseline | 0.692557 |
| jc_b (L23→L18) | shuffled_probs | 0.438582 |
| jc_b (L23→L18) | shuffled_tokens | 0.992320 |
| jc_b (L23→L18) | both | 0.692557 |

### Delta/SE per плечо (formal — юнит=позиция; doc — юнит=документ)

| контраст | delta | se | t | direction | pass | se_doc | t_doc |
|---|---|---|---|---|---|---|---|
| jc_a / shuffled_probs | -0.015551 | 0.000481 | -32.35 | decrease | fail | 0.001046 | -14.87 |
| jc_a / shuffled_tokens | +0.801707 | 0.001761 | +455.23 | increase | PASS | 0.004539 | +176.62 |
| jc_a / both | -0.000000 | 0.000000 | -0.61 | null | fail | 0.000000 | -0.64 |
| jc_b / shuffled_probs | -0.253975 | 0.002338 | -108.64 | decrease | fail | 0.006662 | -38.12 |
| jc_b / shuffled_tokens | +0.299763 | 0.002355 | +127.30 | increase | PASS | 0.011184 | +26.80 |
| jc_b / both | +0.000000 | 0.000000 | +0.30 | null | fail | 0.000000 | +0.29 |

### Направление

- jc_a / shuffled_probs: t = -32.35 (decrease) — gap падает
- jc_b / shuffled_probs: t = -108.64 (decrease) — gap падает
- jc_a / shuffled_tokens: t = +455.23 (increase) — gap растёт
- jc_b / shuffled_tokens: t = +127.30 (increase) — gap растёт

**веса несут сигнал, направление противоположно ожиданию runbook (shuffled_probs|jc_a: t=-32.35, shuffled_probs|jc_b: t=-108.64, shuffled_tokens|jc_a: t=+455.23, shuffled_tokens|jc_b: t=+127.30)**

### Нуль: N2: 1/sqrt(D)=0.03125 (пол ПОСТРОЧНОГО векторного косинуса, null_registry.json); gap_null = 1 − 0.03125 = 0.96875; N2 — нуль на строку (sd одного дро), поправка √n к среднему по позициям не применялась (per-row конвенция, санкционирована runbook)

- baseline jc_a = 0.084330 vs gap_null = 0.96875: baseline ≪ пола (когерентные слои — мост несёт сигнал)
- baseline jc_b = 0.692557 vs gap_null = 0.96875: baseline ≪ пола (когерентные слои — мост несёт сигнал)

### Провенанс

git diff --numstat (свои изменения): — (свои файлы новые)
новые файлы (untracked):
  ?? experiments/_audit_checks/s1b_weight_path.py
  ?? results/_audit_checks/s1b_weight_path.json
  ?? results/_audit_checks/s1b_weight_path_r1.json
  ?? docs/dynamic/STRAYED_S1B_RESULT.md

Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments*.md`) не тронут.

S1B_DONE
