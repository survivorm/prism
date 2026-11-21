# Промт (СОКРАЩЁННЫЙ, ≤15 мин): ревью r12-ответки + TZ r6.1 + код r5

Ты — внешний ревьюер. Бюджет: 15 минут. Если пункт не успевает — «НЕ ПРОВЕРЕНО»
в NOTES и дальше. Не гонись за полным пересчётом всех 16 клеток: SPOT-CHECK
по 1–2 клеткам на каждый пункт. Не правь файлы (только читай).
КД: /home/survivor/work/prism. Интерпретатор: .venv/bin/python.

## Файлы (объект ревью)
1. `docs/AT2e_response_r12.md` — ответка (M1–M4 + 4 мелочи, все приняты).
2. `docs/AT2e_prereg.md` — ТОЛЬКО блок `**r6.1 (ревью r12 ...` (шапка).
3. `experiments/at2/AT2e.py` — код r5: `kappa_gate_r61`, `_analytic_s_floor`,
   `s_floor_guard`, `measure_s_floor`, `_linear_fail_cause`, S16a–g, константы
   (SEED_SFL, N_SF_DIRS, N_ASCENT).
4. `experiments/at2/at2e_artifact_summary.py` — правки (counterfactual len,
   tprime_na, property, fail_cause, rel_gn_last, analytic в decomp).

Источники истины: `results/AT2e_t4_main_r4_pulled/at2e_s1_r4.json` (маппинг по
`cell_id`; floor = `gates.G_floor.floor_global`), `results/AT2e_t4_main_pulled/
at2e_s1_r3.json` (λ), `results/AT2e_t4_main_r4_pulled/at2e_s1_r4_summary.json`.

## SPOT-CHECK (по 1–2 клетки/пункту)

**M1 (c13)**: recovery a_hi: q8/floor, s8 (ожидаемо 13.94 / 0.5974), r6-порог
(ожидаемо 0.2142) — пересчитать из `verify.per_amp.a_hi` (клетка c13,
amplitude_grid=recovery) + floor_global + `verify.s_floor`. А-масштаб:
(2κ8−q8) ratio prim/rec при a_hi и a_lo (ожидаемо ~0.10 и ~0.82). c13 primary
a_hi: s8=0.9747, Q8=85.63 — сверить.

**M2 (c1)**: k7: s=0.7419, S_floor=2.651, порог=0.936, крит. S_floor=2.102
(запас 1.26×) — пересчитать (a_hi). k8: s=0.6062, порог=6.24. Машинная
проверка headline-устойчивости: из `verdicts.per_cell` выкинуть c1 (SHO→NT) —
11 FOUND+SHO, 4 домена, n_found=4.

**M3**: eps_share(a_lo, τ=0.01): trained c8/c10/c12/c14 (0.368/0.516/0.505/0.812)
vs null (0.115/0.116/0.088/0.110) — сверить по 2 trained + 2 null.

**M4**: λ(v*) = `ascent.lambda_vstar` по cell_id: c2 (9.447→4.615), c4
(60.35→25.59), c12 (43.29→52.70) r3 vs r4; `ascent_stop` все 16 = power_limit;
`ascent_converged` все False.

**Мелочи**: (1) в `at2e_artifact_summary.py` строка unchanged_n = len(cells_p)
(не len(cells)); в r4-сводке unchanged_n было 17, counts sum 16; (2)
tprime_gain_margin_na=True в новой сводке при r4-данных (max_needed=0.182);
(3) c6: L2 primary 1.7665 / recovery 0.8128 (из r4-артефакта).

## TZ r6.1 — согласованность с кодом r5
1. S_floor 18 направлений: b0[0](0) + v*(2) + 16 gQR(2) = 32 ф.-э./клетку —
   сверить с `measure_s_floor` (N_SF_DIRS=16, gqr_directions(N_SF_DIRS,
   cell_id, SEED_SFL)).
2. SEED_SFL=9000: нет пересечения с ref_seed = SEED + L*8 + doc*2 + 1000
   (L∈{11,12}, doc 0..3 → 1088..1102) и SEED_NULL=1234.
3. Двойной порог: формулы в TZ (б) == формулы в `kappa_gate_r61` (порядок,
   max(q,floor)); расхождение: в окне → blocked, вне окна → report-only;
   оба не пройдены → шумовой. R1-гард: S_floor,k==0 → A_k.
4. Правило для c1: «c1 → NT ⟺ A_8 < 0.265; иначе SHO» — выводимо ли из
   правил TZ (s8=0.6062, q8/floor=1.31, S_floor,8=2.728, k8 в окне, k7 вне)?
   Проверить, что A_8 < 0.265 ⟺ s8 > 3·A_8/1.31 (да: 0.6062·1.31/3 = 0.2650).
5. N_ASCENT=16: `N_ASCENT = 2 if SMOKE else 16`; budget 936 ф.-э. = 8×6.5×18.
6. Смета: 7346 + 576 + 936 = 8858; темп r4: 7346/62.3 мин ≈ 118 ф.-э./мин →
   8858/118 ≈ 75 мин?? — ПРОВЕРИТЬ (TZ пишет 52–58 мин при темпе ~195; откуда
   195 — если темп r4 на деле 118, смета завышена и это не баг кода, но
   расхождение в TZ — MINOR/NIT).

## Код r5 — 3 проверки (не запускать модель)
1. `kappa_gate_r61` — exec точного фрагмента (.venv/bin/python, import модуля
   или копирование функции) на 4 сценариях: оба порога пройдены (в окне →
   blocked); оба не пройдены (шумовой, не блокирует); расхождение в окне →
   blocked; расхождение вне окна → не блокирует.
2. S16f/g: синтетика — z0 torch (S_LEN,8), pwin — dict {s: np.array} (тип
   production-функции make_pwin); exp = 2.0*(ULP32*4.0)**2*0.5.
3. Каскад: `measure_s_floor` возвращает `vstar_probe_md5` (ключ не удалён —
   потребители), `probe_md5s`, `analytic_per_k`, `n_dirs`; `verify_vstar`
   использует `kappa_gate_r61` (нет остатков `kappa_gate_r6(`); summary
   обрабатывает отсутствие `analytic_per_k` (r4-артефакт).

## Формат (ФАЙЛ: docs/dynamic/AT2e_r12_review.md)
```
# Ревью r12 (ответка + TZ r6.1 + код r5)
## M1..M4 + мелочи (СОВПАДЕЛО/РАСХОДИТСЯ/НЕ ПРОВЕРЕНО + значения)
## TZ r6.1 (по пунктам 1–6)
## Код r5 (по пунктам 1–3)
## NOTES (STOP/НЕ ПРОВЕРЕНО)
## VERDICT: PASS | REVISE | FAIL
```
MAJOR — только: число в ответке расходуется с пересчётом >4 зн.; формула TZ
не совпадает с кодом; правило для c1 не выводимо из TZ. VERDICT: PASS — можно
в смок; REVISE — перечислить правки; FAIL — блокирующее.

**Финальный маркер (конец вывода И конец файла): REVIEW_R12_DONE**
