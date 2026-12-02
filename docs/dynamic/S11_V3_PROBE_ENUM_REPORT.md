# S11 r4-а: зонд точного перебора j' (S11_V3_PROBE_ENUM) — отчёт

**Status:** `ANSWER_NO` (скоуп: канал `inf`, per d, 4 пилот-дока × 3 d, enum-панель 4 клетки/канал) — точный перебор всех j' в count-классе НЕ выводит `inf` в гейт мощности mde_80(10) ≤ floor ни в одном d; ступень (a) лестницы r4 закрыта по inf. Это ответ зонда, не вердикт машины S11.

Machine: `s11-v3-probe-enum` (machine_subrevision=3), kind=probe. ТЗ: `docs/TZ_S11_R4_ENUM.md` rev2.

- start `2026-12-02T02:37:22` → finish `2026-12-02T02:37:29`, wall 6.8 s
- model `gpt2` device `cpu` dtype `fp32` threads 4, батч=1, eager
- script sha `678bff52609c665c`, tz sha `565d17b5da380db3`, zoo-artifact sha `d99e2c1645ace89b`, pool sha `251ea70a8c6925a2` (fp `36f68b77ea1c6707`)
- строк выбрано 96, форвардов план/факт 4360/3919 (разрыв 441 — измерений из кэша (j,jp), 8 base/identity), identity_dev_max 0.0
- артефакт: `/home/survivor/work/prism/results/local_probe/s11_v3_probe_enum_r3.json` (копия `/tmp/s11_enum_r3.json`), лог `/home/survivor/work/prism/logs/S11/s11_v3_probe_enum.log` (md5 до финальных сводок (3 строки) `5ec85ea17fb79e4a7854b3ef3affe064`; md5sum полного лога 228abe767ecf19895aa5800b51763969), log_copy `/home/survivor/work/prism/logs/S11/s11_v3_probe_enum_r3.log`

## Гейты машины (ТЗ §4)

| gate | значение |
|---|---|
| G-plan | True (96 строк == план zoo: j/w/tok/n_cand, jp in candidates) |
| G-zoo | ok=True skipped=False max_dev=0 n_checked=96 tol=1e-06 |
| G3-coverage | True (per-row n_fwd == n_cand; независимый свидетель len(jps) == n_cand) |
| G2 | True (j' != tok по всем подстановкам) |
| G1/G3-identity | True (max|ce0-ce0b| = 0.0) |
| zoo_check (инфо) | max_dev=0 n_checked=96 r(enum rows, zoo rows)=0.992472 |

## Панель per channel x d (enum-панель: 4 контраст(ов) на d)

| channel | d | n_cells | sd | med|delta_in| | floor | mde80_10 | mde80_coef_of_n | mde/floor | ok_mde<=floor | n_cells_req | zoo floor (вторично) | mde/zoo_floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inf | 1 | 4 | 0.902733 | 0.167915 | 0.0167915 | 0.474592 | 0.897961 | 28.2639 | False | 7989 | 0.0146276 | 32.445 |
| kl | 1 | 4 | 0.841172 | 0.0995083 | 0.00995083 | 0.442228 | 0.836725 | 44.4413 | False | 19751 | 0.0146276 | 30.2324 |
| margin | 1 | 4 | 1.05614 | 0.275735 | 0.0275735 | 0.555244 | 1.05056 | 20.1368 | False | 4055 | 0.0146276 | 37.9586 |
| d_top1p | 1 | 4 | 0.0478714 | 0.0340163 | 0.00340163 | 0.0251674 | 0.0476183 | 7.39863 | False | 548 | 0.0146276 | 1.72054 |
| inf | 8 | 4 | 0.0583998 | 0.0315863 | 0.00315863 | 0.0307025 | 0.0580911 | 9.72019 | False | 945 | 0.00274564 | 11.1823 |
| kl | 8 | 4 | 0.0150465 | 0.0114301 | 0.00114301 | 0.00791038 | 0.014967 | 6.92066 | False | 479 | 0.00274564 | 2.88107 |
| margin | 8 | 4 | 0.0902196 | 0.05827 | 0.005827 | 0.047431 | 0.0897427 | 8.13987 | False | 663 | 0.00274564 | 17.2751 |
| d_top1p | 8 | 4 | 0.0217794 | 0.0108331 | 0.00108331 | 0.01145 | 0.0216643 | 10.5695 | False | 1118 | 0.00274564 | 4.17027 |
| inf | 16 | 4 | 0.0616264 | 0.0332006 | 0.00332006 | 0.0323987 | 0.0613006 | 9.7585 | False | 953 | 0.00152783 | 21.2057 |
| kl | 16 | 4 | 0.0142145 | 0.0044973 | 0.00044973 | 0.00747297 | 0.0141394 | 16.6166 | False | 2762 | 0.00152783 | 4.89122 |
| margin | 16 | 4 | 0.078835 | 0.045765 | 0.0045765 | 0.0414458 | 0.0784183 | 9.05623 | False | 821 | 0.00152783 | 27.1272 |
| d_top1p | 16 | 4 | 0.0192917 | 0.0103746 | 0.00103746 | 0.0101422 | 0.0191897 | 9.77597 | False | 956 | 0.00152783 | 6.6383 |

## Разложение дисперсии строк (вердиктный канал inf, ТЗ §2/B2)

| d | arm | n_rows | med_sd_jp | Var_MC | Var_zoo_rows | Var_enum_rows | mc_frac | residual |
|---|---|---|---|---|---|---|---|---|
| 1 | high | 16 | 0.0314204 | 0.0327306 | 0.0763541 | 0.044862 | 0.4287 | -0.0012385 |
| 1 | low | 16 | 0.0360005 | 0.933294 | 4.1957 | 3.00202 | 0.2224 | 0.260384 |
| 8 | high | 16 | 0.0336329 | 0.0105198 | 0.00318696 | 0.00802175 | 3.301 | -0.0153546 |
| 8 | low | 16 | 0.0357678 | 0.0246957 | 0.00281098 | 0.00204627 | 8.785 | -0.023931 |
| 16 | high | 16 | 0.0314612 | 0.00131237 | 0.00516751 | 0.00145003 | 0.254 | 0.00240511 |
| 16 | low | 16 | 0.0423863 | 0.0189689 | 0.0105974 | 0.0187224 | 1.79 | -0.027094 |

Кандидатов всего 4352, отброшено значений (n_nan) 0; размер бачкета: медиана 20.0, min 8, max 122 (claim `bucket_size`).

**Оговорка по разложению (по внешнему ревью, MAJOR-3):** identity `Var_zoo_rows ≈ Var_enum_rows + Var_MC` на 16 строках/arm неустойчива: в 4 из 6 комбинаций |residual|/Var_zoo > 0.4, и `mc_frac` превышает 1 (3.30 / 8.79), что при точной identity невозможно. Причина — замер: `sd_jp²` тяжёлохвостово (d=1 low max `sd_jp` = 3.755614224930825 при медиане 0.036), `mean(sd_jp²)` держится на 1–2 строках. LOO по одной строке (claim `decomp_loo`): d=1 high: [0.14087211174663639, 0.45709943081964205], d=1 low: [0.013157362011197521, 0.23726942349347704], d=8 high: [0.7074216051850822, 3.517425365601507], d=8 low: [4.613809470509964, 9.370148840363806], d=16 high: [0.22134102412388793, 0.26978218403582976], d=16 low: [0.33597793430821044, 1.9091137010647523]. Вывод о MC-шуме подстановки делается по панели mde (FAIL-ENUM) и по zoo-сравнению, НЕ по `mc_frac`.

## Сравнение с zoo (MC-подстановка): направление изменения (MAJOR-4)

| d | zoo mde/floor | enum mde/floor | n_cells_req (enum-панель) | n_cells_req (zoo-панель) |
|---|---|---|---|
| 1 | 38.181 | 28.264 | 7989 | 14578 |
| 8 | 5.822 | 9.720 | 945 | 339 |
| 16 | 18.344 | 9.758 | 953 | 3365 |

Числа zoo — из `table_by_channel.inf` zoo-артефакта (пересчёт по артефакту, не из ТЗ-прозы). Перебор j' уменьшил mde/floor при d=1 (38.18 → 28.26) и d=16 (18.34 → 9.76), а при d=8 — **инверсия** (5.82 → 9.72): одиночный бросок j' в zoo частично взаимокомпенсировался в средних по arm, перебор эту компенсацию снял. Гипотеза r4-а («MC-шум подстановки — узкое место») не подтверждена ни в одном d: даже без MC-шума гейт не достигается, на d=8 — хуже.

## Вердикт

**verdict = FAIL-ENUM**  (вердиктный канал `inf`, per d; usable per d: `{"1": true, "8": true, "16": true}`)

- `d_top1p_signal` = False (описательно, на вердикт не влияет)

Исполняемое правило (`verdict_rule` из артефакта):

```
channel=inf, per d in [1, 8, 16]; panel = 4 cell-contrasts delta_cell(doc,d) = mean(val_row high) - mean(val_row low) where val_row = mean over ALL bucket j'; floor = 0.1 * median(|delta_cell| over those 4 cells, same enum panel); mde80_10 = 1.6625 * sd(delta_cell) / sqrt(10); mde80_coef_of_n = coef_n(10) * sd(delta_cell) / sqrt(10). usable(d): mde80_10 and floor are not None, floor > 0 and n_cells >= len(DOCS)=4. Branch order (N3, deterministic): (1) INSTRUMENT_DEFECT if any gate in {g_plan, g_zoo, g3_coverage, g2, identity} is not ok (g_zoo ok=null, i.e. --skip-gzoo, counts as not ok: a run that did not reproduce the zoo MC values publishes no verdict); (2) PASS-ENUM if exists usable d with mde80_10 <= floor AND mde80_coef_of_n <= floor; (3) PASS-ENUM_WEAK if exists usable d with mde80_10 <= floor but no d satisfies both; (4) FAIL-ENUM if ALL d are usable and for every d mde80_10 > floor; (5) INSUFFICIENT otherwise (some d not usable and no PASS above). d_top1p_signal = (d_top1p satisfies PASS criteria on some usable d) AND (verdict != PASS-ENUM); it never changes the verdict. corr-gate is not applied to inf (self-calibrated: inf is both the channel and the floor reference, TZ rev2 M1).
```

## Следующий шаг

лестница (a) закрыта по inf: перебор j' не выводит inf в гейт мощности ни в одном d (MC-шум подстановки — не узкое место, см. сравнение с zoo). Бюджет мощности — ниже. Следующий шаг r4 = (b) док-парный тест на полном 16-доковом пуле (wiki n16; пилот шёл на 4 доках): смена наблюдаемой (парная схема), а не просто добавление доков (ТЗ §3).

Бюджет мощности (MINOR-5): `n_cells_required(inf)` = 7989 (d=1) / 945 (d=8) / 953 (d=16) клеток на d; пул из 4 доков даёт 4 клетки на d — масштабирование пула само по себе гейт НЕ открывает (16-доковый пул — в ~59 раз меньше требования d=8); ступень (b) требует смены наблюдаемой, а не только доков.

Числа взяты из артефакта `s11_v3_probe_enum_r3.json`; лог — `s11_v3_probe_enum.log`.

S11_V3_PROBE_ENUM_DONE
