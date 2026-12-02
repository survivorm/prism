# S11 r5 — CLAIM (`s11-v3-probe-r5`, machine_subrevision 1)

**Status:** `S11_RESIDUAL` (closure по Q1/Q2/Q5). Самообъясняющий claim: правила ниже — исполняемые, числа — с указанием источника (путь + поле).

## Машина и провенанс

- `machine = s11-v3-probe-r5`, `machine_subrevision = 1`, `kind = probe`, `supersedes: none`
- `script_sha256 = e21265ded9cf537df367cac0ec273f10149ef22bc2e6d5da7d7b6515a34a2da3`
- `tz_sha256 = 6729fcfbd4e9f96f6c0284ae1762bd36a8b83a4035f6d4617109fb0d804ff9e8` (`docs/TZ_S11_R5_TRIVIAL.md`, v6, ревью R5 = PASS)
- `store_sha256 = ca6719818e5e2128ff168d2ae0d3aeaaa8ff9c503aaa7a4767b7d3df978dadbc` (до) / `ca6719818e5e2128ff168d2ae0d3aeaaa8ff9c503aaa7a4767b7d3df978dadbc` (после; стор только читался)
- `pool_sha256 = 251ea70a8c6925a21f50aba141a28d8e4a53c10fa019810119b2b0ce176692ca`, `pool_fp = 36f68b77ea1c6707`, model `gpt2`, device cpu, dtype fp32, threads 4, seed 20261202
- `started_at = 2026-12-02T12:56:25`, `finished_at = 2026-12-02T13:16:22`, `wall_s = 1197.7`, `n_forwards = 1195` (оценка до перебора 1793.5, гейт 2400)
- `marker = S11_V3_PROBE_R5_DONE`

## Правила (исполняемые)

- `pool_rule`: кандидаты подстановки — уникальные id контекста `ids[0..t]` того же count-класса `bucket(cnt_t[id])` (`B1 = 1`, `B2 = 2..3`, `B3 >= 4`), `id != ids[j]` (код: `s11_v3_probe_zoo.py:123/137` через `enum.candidates`); пересчитано и сверено с планом стора: 384 строк, расхождений 0.
- `screen_rule` (НЕ меняется): `|inf_screen| >= K*floor_d`, `K = 100.0`, `floor_d = {"1": 0.0146276072, "8": 0.002745638, "16": 0.0015278324}` (источник: `s11_v3_probe_16s.json.floor_d` = `s11_v3_probe_zoo.json` `table_by_channel.inf.floor`); `inf_screen = ce0 - cej(плановый j')`, `ce = -log p(y)`.
- `stability_rule` (НЕ меняется, унаследовано от r4-b): `mean_inf` = среднее по ВСЕМ j' бачкета; устойчиво iff `sign(mean_inf) == sign(inf_screen)` и `|mean_inf| >= S*K*floor_d`, `S = 0.5`; усечение top-20 по `|inf_screen|` (tie-break `(-|inf|, doc, d, i, arm)`) — из стора, не пересчитывается.
- население стадии A/B/Q5: 384 строки стора (`rows[]`, `status == ok`, `selected`), доки 0..15, `t = 224`, `d in [1, 8, 16]`, `j = t+1-d-i`, `i in [0,96)`; пилот 0..3 vs новые 4..15 различаются только публикацией (вердикт r4-b не переоткрывался).

## Вопросы и вердикты

- **Q1 = POSITION_NOT_TOKEN**: `count_null = 11` из 22 (`store stats.null.records[].extreme`), ожидание `sum(1/n_cand) = 1.3351`, пуассон-биномиальное `P(X>=11) = 7.056e-09`; правило: `count >= 5` и `P < 1e-06`.
- **Q2 = THRESHOLD_NOT_RARE**: доли прошедших по дозам d1 = 6/128 = 0.04688, d8 = 6/128 = 0.04688, d16 = 16/128 = 0.125 (`store rows[]`, `|inf| >= K*floor_d`); правило: доля > 0.02 в любой дозе `d >= 8`.
- **Q3**: вердикт r4-b `DETECTED_STABLE` переопубликован без изменения; его скоуп — «есть >= 1 событие, пережившее точный перебор бачкета». См. `q3_note` артефакта.
- **Q4** (описательно, без ярлыка): население `stable и inf_screen < 0` — 13 событий новых доков (+ 4 пилотных, контроль); `n_eff_rule = descriptive`; `empty_S_plus_total = 2`. Скалярный ярлык прицельности не публикуется (`INSTRUMENT_TOO_COARSE`).
- **Q5 = PRIOR_DOES_NOT_EXPLAIN**: Spearman `rho_s(-|inf_screen|, pen(jp)) = -0.09943`, n = 384, порог -0.8; `pen(j') = -lp0[j-1, j']` (логиты позиции `j-1` предсказывают токен `j`), `lp0` — из стадии A. Второй (справочный) коэффициент: `rho_s(inf, pen) = -0.1189`.
- **Q6 = NOT_WINDOW_SPECIFIC** (вторично, в closure не входит): `{"8": {"in": 0.046875, "in_matched": 0.0625, "out": 0.0}, "16": {"in": 0.125, "in_matched": 0.125, "out": 0.03125}}`.

## Closure

`closure = S11_RESIDUAL` (правило ТЗ §2: ACCOUNTED = все три вопроса в пользу тривиального вычета; RESIDUAL = любое отрицание; PARTIAL — защитная ветка с `INSTRUMENT_DEFECT`). Q3/Q4/Q6 в closure не входят.

## Гейты

| гейт | ok | значение |
|---|---|---|
| G5-1 | True | max|ce0_стор-dev| = 0.000e+00 (tol 1e-12); identity max|ce0-ce0b| = 0.000e+00; docs=16 |
| G5-2 | True | jps 26 событий == пересчёт бачкета (множество + len == n_cand) для всех; иначе STOP — провалов нет |
| G5-3 | True | кандидатов измерено 938, share_y in [0, 0.9864] (ассерт на каждом: [0,1]); None в inf/share_y/pen = 0 (share 0, inf 0, pen 0); вырожденных кандидатов (sum p0*pos=0, вне знаменателя)=0; NO_CANDIDATES (n_usable<3)=0 (поля пустые, не STOP); медиана (b)=null при S+=пусто (2 событий, не NaN); rho_s вычислим=True |
| G5-4 | True | kl из lp0/lpj vs стор: max|dev|=0.0 (tol 1e-06), n=5 |
| G5-5 | True | pen = -lp0[j-1, jp]; сверка с усечённым форвардом: doc0 |dev|=5.25e-06, doc1 |dev|=1.14e-05 (tol 0.0001); буквальная форма ТЗ -lp0[t-1,y] равна ce0: False (см. deviations) |
| G5-6 | True | точный двусторонний Fisher (minlike, math.comb), chi2 не используется; by_band p=3.14543e-05; сверка со scipy: p_scipy=3.14543e-05 |dev|=0.00e+00 (tol 1e-09); Q6 d16 |dev|=0.00e+00 |
| G5-7 | True | n_fwd_est=1793.5 напечатан до перебора; факт n_forwards=1195 <= 2400 |
| G5-8 | True | dump_json_atomic(allow_nan=False) выполнен: NaN/Infinity отсутствуют (san() на payload), numpy-типы сняты |
| G5-9 | True | CJK-гейт по артефакту/докам: hits=[] |
| G5-10 | True | запрещённые формулировки (ТЗ §5) в артефакте/доках: hits=[] |
| G5-11 | True | median = np.median (среднее двух центральных при чётном n); p99 = sorted[floor(0.99*(n-1))] (lower, = np.percentile(method='lower')); G5-11; объявлено и напечатано (медианы share_y, p99 не используется как решающая величина) |
| G5-12 | True | населения: 384 строки (по дозам {"1": 128, "8": 128, "16": 128}; новые доки на дозу {"1": 96, "8": 96, "16": 96} = 12x8 = 96), прошедших 28; частоты считаются по всем строкам (усечение top-20 касается только перебора бачкета, не частот); стадия E: 192 строк за окном |
| G5-13 | True | share_y == 1 на 12 синтетических клетках (p0[y] x delta), tol 1e-09 |

## Источники каждого числа

- `screen_rates{by_d, by_band}`, `fisher{by_d, by_band}`, `null{}`: `s11_v3_probe_16s.json` → `rows[].inf/d/i`, `floor_d`, `stats.null.records[].extreme/n_cand`
- `targeting`: собственная стадия B (`store events.new.list` + `events.pilot.list`, jps — из стора, поле `jps`), `lp0/lpj` — стадия A прогона
- `pen`: `-lp0[j-1, jp]`, `jp` — `store rows[].jp`, `inf` — `store rows[].inf`
- `beyond_window`: стадия E прогона (i in [96,192)) + база из `store rows[]` (i in [0,96))
- `closure`: Q1/Q2 (диск) и Q5 (рантайм); артефакт `s11_v3_probe_r5.json`

## Ограничения (ТЗ §8)

1. Другая модель / другой пул — вне объёма (в пине 16 доков, репликация исчерпана).
2. Attn/grad-каналы не считались (lean-4).
3. Причинность не устанавливается.

S11_V3_PROBE_R5_DONE

S11_R5_DONE
