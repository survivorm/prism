# TZ S11 r4-а (rev2): точный перебор j' (S11_V3_PROBE_ENUM)

**Статус:** ТЗ зонда (не вердикт). Одна машина, один прогон. Rev2 — по внешнему ревью
`docs/dynamic/TZ_S11_R4_ENUM_REVIEW.md` (VERDICT: REVISE; B1–B3 + M1–M9 закрыты, см. §7).

**Предыстория (факты из артефактов):** dense-зонд (`s11_v3_probe_dense.json`) и zoo-зонд
(`s11_v3_probe_zoo.json`, r2, sha `d99e2c1645…`) показали: T35-носитель «within-cell
high-vs-low на 4 пилот-доках» не проходит гейт мощности ни для одного канала (лучший
mde/floor по zoo: `d_top1p` d8 = 5.61, `attn_mass_rel` d1 = 5.73, `inf` d8 = 5.82;
pooled-панель `inf` all = 86.92 — эталон для вердикта §3: per-d, т.е. 5.82). В обоих
зондах каждое положение `j` измерялось с **одной MC-подстановкой** `j'` (выбор из
count-класса бачкета, `n_cand` 8…122, медиана 20). Гипотеза r4-а: значительная часть
`σ_b` — это шум MC-выбора `j'`; точный перебор всего бачкета его убирает без изменения
дизайна.

## 1. Цель
Ответить одним прогоном на вопрос: **если убрать MC-шум подстановки, проходит ли
`inf` гейт мощности?** (mde_80(10) ≤ floor на per-cell контрасте high-vs-low.) Плюс —
измерение доли MC-шума в дисперсии строк (разложение, §2). `d_top1p` (P(y)-сдвиг,
только logits, нулевая доп. стоимость) меряется вместе — в zoo у него минимальный
mde/floor (5.61, d8); он публикуется описательно и НЕ вносит вердикт. Если `inf` не
пройдёт, а `d_top1p` пройдёт — это сигнал для следующего шага (не вердикт r4-а).

## 2. Дизайн (зафиксирован до прогона)
- **Пул/клетки:** ТО ЖЕ, что zoo r2: 4 пилот-дока (doc 0..3, T=225, t_pred=224),
  d ∈ {1,8,16}, 12 клеток. Выборка позиций — **бит-в-бит воспроизводимая**: тот же код
  `build_window` + `stratify` (те же сид-функции `sel_rng`, те же `W_WINDOW=48`,
  `W_WINDOW_EXT=96`, `N_PER_ARM=4`) → те же 96 строк (js из плана zoo, артефакт
  `results/local_probe/s11_v3_probe_zoo.json`, поле `plan`). Скрипт обязан АСЕРТНУТЬ
  совпадение каждой выбранной строки с планом zoo (G-plan, §4).
- **Подстановка:** для каждой выбранной строки `(j, tok)` — **перебор ВСЕХ** `j'` в
  бачкете `candidates(cnt_t, ctx_ids, tok)` (тот же генератор бачкета, что zoo).
  G2: `j' != tok` (по всем подстановкам).
- **Каналы:** `inf`, `kl`, `margin`, `d_top1p` — все только из logits (base +
  substituted). `inf = ce0 − cej`; `kl = Σ exp(lp0)·(lp0−lpj)`; `margin =
  margin(lp0,y) − margin(lpj,y)` (определения zoo, строки ~850–870); `d_top1p =
  P_j(y) − P_0(y)`. Экзотические (attn/grad/hidden/greedy) — НЕ в этом прогоне:
  их включение требует других форвардов (output_attentions/backward) и не меняет
  вопрос r4-а, который поставлен для `inf`.
- **Значение строки:** `val_row(ch) = mean_{j' в бачкете} delta(ch, j')`;
  `sd_jp(ch) = std_{j'}(delta)` (ddof=1; бачкет size 1 → None). NaN-кандидат:
  «форвард выполнен, значение отброшено» — публикуется `n_nan` по строке;
  `n_nan > 0` не аннулирует прогон (G3-coverage требует `n_fwd == n_cand`, т.е. все
  форварды выполнены, а не все значения конечны).
- **Контроль воспроизводимости zoo (G-zoo):** `jp` из плана (поле `jp`, один из
  членов бачкета) — его `inf`-дельта сверяется с `rows` zoo-артефакта (по (doc,d,i))
  — max|diff| ≤ 1e-6, иначе crash ПОСЛЕ форвардов (блок assert, как в zoo).
  Форварды: батч=1 (одна последовательность на вызов), `threads=4`, `eager` — ТО ЖЕ,
  что zoo (`rate_s_per_forward=0.858`). `n_threads` публикуется в claim.
- **Разложение дисперсии (обязательный вывод; B2-формула):** для каждого
  (d, arm ∈ {high, low}) по 16 строкам:
  - `sd_jp` по строкам (как §2), медиана `med_sd_jp`;
  - `Var_MC = mean_rows(sd_jp^2)` — дисперсия ОДИНРОЧНОГО броска `j'` (шкала zoo);
  - `Var_zoo_rows = Var(zoo row values)` — дисперсия СТРОК из zoo-артефакта (те же
    16 строк, поле `rows`), ddof=1;
  - `Var_enum_rows = Var(enum row values)` — дисперсия значений ПОСЛЕ перебора;
  - `mc_frac = Var_MC / Var_zoo_rows` — доля MC-шума в дисперсии zoo-строк
    (по построению Var_zoo_rows ≈ Var_enum_rows + Var_MC — расхождение публикуется
    как `decomp_residual = Var_zoo_rows − Var_enum_rows − Var_MC`);
  - публиковать `n_cand` рядом с `sd_jp` (per-row в артефакте).
  Числитель и знаменатель — одной шкалы (одиночный бросок vs одиночные строки zoo).
  Панель mde (ниже) строится по пер-cell контрастам, не по строкам.
- **Панель mde (иерархия zoo):** `delta_cell(doc, d) = mean(val_row high) −
  mean(val_row low)` (4 значения на d); per d: `mde_pack([delta_cell])` → mde80_10
  (frozen), mde80_coef_of_n, floor, mde_over_floor, ok_mde80_le_floor,
  n_cells_required (то же определение, что zoo `table_by_channel`, per-d).

## 3. Вердикт зонда (пред-объявлен; M1–M3 закрыты)
Для `inf` (вердиктный канал), per d ∈ {1,8,16}:
- **PASS-ENUM**: ∃ d: `ok_mde80_le_floor(inf, d)` И то же inequality держится при
  `coef_of_n(10)` (t-коэффициент, не frozen) — т.е. PASS устойчив к выбору коэффициента.
- **PASS-ENUM_WEAK**: ∃ d: `ok_mde80_le_floor` по `COEF_FROZEN`, но НЕ по
  `coef_of_n` — публикуется, НЕ считается полным PASS; следующий шаг = (b).
- **FAIL-ENUM**: для всех d `mde80_10(frozen) > floor` — лестница (a) закрыта;
  следующий шаг r4 = (b) док-парный тест. (Если `d_top1p` при этом проходит —
  публикуется как сигнал, на вердикт r4-а не влияет.)
- **INSUFFICIENT**: `mde`/`floor` is None (median|Δ|=0, sd не определён, `n_cells < 4`
  на клетке) — результат «неопределено», следующий шаг = (b); молчания нет.
- **INSTRUMENT_DEFECT**: любой FAIL гейта §4 — вердикт не читается.
- Corr-гейт к `inf` не применяется (самокалибровка: `inf` — и канал, и эталон floor).

## 4. Гейты машины
- **G1/G3-identity:** без подстановки `delta = 0` бит-в-бит (все каналы, все 4 дока;
  повторный base-форвард, как zoo).
- **G-plan:** 96 строк == план zoo: (doc, d, i, j, w, tok) И `n_cand == plan.n_cand`
  И `jp ∈ candidates(...)` (M6: закрывает дрейф генератора бачкета). Несовпадение →
  crash `G_PLAN_FAIL` ДО форвардов.
- **G-zoo:** 96 MC-подстановок (`jp` из плана) воспроизводят zoo `rows.inf`
  (tol 1e-6; батч=1, threads=4, eager — см. §2).
- **G3-coverage:** `n_fwd(строки) == n_cand(строки)` по каждой строке (публикуется
  per-row; нарушение → crash).
- **G2:** `j' != tok` по всем подстановкам (assert в цикле).
- **C_sha:** sha256 ТЗ + sha256 скрипта в артефакте; **trackio**
  (`expS11_probe_enum_r1`, config: started_at ISO, device, model, log, revision=r1,
  script_sha, seed, pool_sha256; первая точка t=0 с config; этапы
  pool/selection/forwards/stats; последняя точка t=duration с finished_at +
  status=ok|crash в finally). `TRACKIO_DIR` не задавать (run_one.sh экспортирует).
- Любой FAIL гейта → `INSTRUMENT_DEFECT`, вердикт зонда не читается.

## 5. Артефакт и провенанс (M4: достаточно для disk-only реанализа)
- Канон: `results/local_probe/s11_v3_probe_enum.json` (+ копия в args.out, паттерн
  zoo `CANON_ART`; оба пути в claim), лог `logs/S11/s11_v3_probe_enum.log` (+ копия
  `/tmp/s11_enum.log`), маркер `S11_V3_PROBE_ENUM_DONE` (конец лога И конца отчёта).
- Claim-поля (полный список): `source, kind="probe", machine="s11-v3-probe-enum",
  machine_subrevision=1, script_sha256, tz_sha256, pool_sha256, pool_fp, model,
  device, dtype, n_threads, seed, coef_frozen, coef_fallback, floor_rel, n_mde_main,
  started_at, finished_at, wall_s, n_fwd_plan, n_forwards, n_rows, identity_dev_max,
  gates {g_plan, g_zoo {max_dev, n_checked, ok}, g3_coverage, g2, identity},
  per_channel[d][ch] {n_cells, sd_delta, median_abs_delta_in, floor, mde80_10,
  mde80_coef_of_n, mde_over_floor, ok_mde80_le_floor, n_cells_required,
  floor_zoo_secondary {floor_zoo, mde_over_floor_zoo}}, decomp[d][arm] {n_rows,
  med_sd_jp, var_mc, var_zoo_rows, var_enum_rows, mc_frac, decomp_residual},
  zoo_check {max_dev, n_checked, ok}, rows (per-row: doc,d,i,j,w,tok,n_cand,n_fwd,
  n_nan, jps, val{inf,kl,margin,d_top1p}, sd_jp{inf,kl,margin,d_top1p}),
  cells, verdict, verdict_rule (строка с исполняемым правилом), md5_log`.
- Запуск ТОЛЬКО: `./run_one.sh s11_probe_enum "python3 -u experiments/_audit_checks/s11_v3_probe_enum.py --log /tmp/s11_enum.log --out /tmp/s11_enum.json"`
  (setsid nohup … &). Ожидание: 4352 + ~8 base ≈ 4360 форвардов, ~1.1–2.2 ч
  (измеренный zoo-рейт 0.858 с/фwd; оценка 1.7 с/фwd консервативна).
  Память до лонча: avail ≥ 10G (гейт run_one.sh).

## 6. Отчёт
`docs/dynamic/S11_V3_PROBE_ENUM_REPORT.md`: таблица per-channel×d (frozen + coef_of_n
+ zoo-floor-вторичка), разложение дисперсии per (d, arm), статусы гейтов, вердикт
(PASS-ENUM / PASS-ENUM_WEAK / FAIL-ENUM / INSUFFICIENT / INSTRUMENT_DEFECT),
след. шаг. Числа — только из артефакта/лога. CJK не писать.

## 7. Rev2-дифф по ревью (для ре-ревью)
- B1: каналы = inf, kl, margin, d_top1p (d_top1p — лучший mde/floor в zoo, 5.61 d8,
  нулевая доп. стоимость); премисса переписана по числам артефакта; вердикт только по
  `inf`; следствие `d_top1p`-PASS при `inf`-FAIL пред-объявлено как сигнал.
- B2: формула разложения одной шкалы (Var_MC vs Var_zoo_rows), arm-раздельно,
  decomp_residual публикуется, n_cand рядом со sd_jp.
- B3: floor считается на ENUM-панели (0.1·median|delta_cell| enum, self-consistent);
  mde/floor против zoo-floor публикуется вторично (не вердиктная).
- M1: вырожденный corr-гейт удалён (самокалибровка). M2: ветка INSUFFICIENT.
  M3: PASS обязан держаться и под coef_of_n (иначе PASS-ENUM_WEAK). M4: claim
  полон (machine/subrevision, per-row массивы, константы, md5_log). M5: батч=1,
  threads=4, eager фиксированы, n_threads в claim. M6: G-plan + n_cand + jp∈cand.
  M7: «Г2»→G2; эталон per-d назван (5.82). M8: канон + копия, оба пути в claim.
  M9: NaN-кандидат = «форвард выполнен, значение отброшено», n_nan публикуется.
