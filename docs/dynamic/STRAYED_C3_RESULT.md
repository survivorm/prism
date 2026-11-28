# STRAYED C3 — результат: E-39c_pre, корень α* и монотонность сетки KL(α)

- Скрипт: `experiments/_audit_checks/c3_alpha_star.py` (sha256 `8e2aac7a0034d5aeb2d1e74ec21dbe647ad617e314c7c960aa9345cbf7ac7dd3`), git head `2edadd17e3b9e1610e6ef418437ff67104c13894`. scipy 1.18.0.
- Машина: `exp39c_pre_recalc` r2 (disk-only; без форвардов; без trackio по прецеденту TZ C2/S2: «реанализ, trackio не обязателен»).

## 1. Корень α* (бюджет KL = 0.05, корень на [0, 0.01])

| метод | α* (sig3) | α* (full) |
|---|---|---|
| linear | 0.00371 | 0.0037130594678311704 |
| spline (PCHIP по 11 точкам + brentq) | 0.00555 | 0.0055476373649120305 |

Метод: `f(α) = KL(α) − 0.05`; f(0) = −0.05 < 0, f(0.01) = 0.084660 > 0 (смена знака подтверждена сеткой).

Интерпретация (в рамках карточки E-39c_pre): бюджет 0.05 пробивается при α ≈ 0.00371 (линейно) / 0.00555 (сплайн) — при ~0.4–0.6 % ротации V_top. Согласуется с вердиктом E-39c_pre: «infeasibility упирается в *tension*, не в тонкий margin» (KL-safe α = ∅, κ'-safe α = [0.7, 0.9, 1.0], пересечение пусто). **α* — интерполяция ИЗМЕРЕННОЙ сетки, не новое измерение** (между двумя точками сетки не было форварда; PCHIP — гладкая интерполяция, не экстраполяция).

## 2. Сетка KL(α) (t≥1, full precision)

| α | KL (t≥1) |
|---|---|
| 0.0 | 0.0 |
| 0.01 | 0.13465984165668488 |
| 0.02 | 0.5807725191116333 |
| 0.05 | 2.330620288848877 |
| 0.08 | 2.812587261199951 |
| 0.1 | 2.9751598834991455 |
| 0.2 | 3.634730339050293 |
| 0.5 | 5.516854286193848 |
| 0.7 | 6.286022663116455 |
| 0.9 | 6.754856586456299 |
| 1.0 | 6.72758674621582 |

## 3. Монотонность

- `kl_monotone_on_grid` = **false** (строгое сравнение, без tolerance)
- нарушение: α 0.9 → 1.0: 6.754856586456299 → 6.72758674621582 (Δ = -0.027270)
- край 0.9→1.0: Δ = -0.027270 — не-монотонность KL на конце сетки; blend-чистота при этом верифицирована в артефакте (`blend_diagnostics.clean_rotation_verified = true`, per-column perturbation точна ∀α). Причина не-монотонности KL не измерялась (C3 — пересчёт, без новых замеров) — причинных утверждений не публикуется.

## 4. Grid vs gate (не путать)

> TWO distinct full-rotation values — cite the right one in the paper: (1) headline FULL surgery (bottom-16 RAW V_new = VU[:,-16:], orthogonalize=False) = kl_decomposition_tied_weights.full = 6.31; (2) the α-blend's ORTHOGONALIZED endpoint (V_new_perp = V_new minus its V_top component) at α=1 = points[α=1].kl_t1 = 6.73. Gap = +0.41 (6.5%): the orthogonalized endpoint is HIGHER than the raw bottom-16 rotation. Both are KL-infeasible. (The ACTUAL E-39a a_random design — bottom-64 random, not bottom-16 — costs 6.10; see v_new_strategy_sensitivity.) — grid = V_new_perp path (NO QR); gate = raw V_new full surgery (gate.value = 6.314577102661133 = kl_full_nats_per_token.mean_real_tokens_t_ge_1)

- gate.value = 6.314577102661133 (raw V_new full surgery); сетка α=1 — 6.72758674621582 (V_new_perp endpoint). Оба ≫ бюджета 0.05 — неисполнимость не зависит от выбора конвенции full surgery.

## 5. Провенанс

staged-изменений от C3: нет (проверено после)
untracked (свои):
  ?? docs/dynamic/STRAYED_C3_RESULT.md
  ?? experiments/_audit_checks/c3_alpha_star.py
артефакт `results/exp39c_pre_recalc.json`: gitignored (results/*.json — артефакт не в git)

Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`, `docs/strayed_experiments_TZ.md`) не тронут (только чтение).

C3_DONE
