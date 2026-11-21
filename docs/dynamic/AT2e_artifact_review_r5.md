# Ревью АРТЕФАКТА r5 (at2e_s1_r5)

Внешний ревьюер. Spot-check ≤40 мин; все числа пересчитаны из артефакта
`results/AT2e_t4_main_r5_pulled/at2e_s1_r5.json` (19 записей cells = 16 primary + 3 recovery)
и сводки `at2e_s1_r5_summary.json` через `.venv/bin/python`. Канон: docs/AT2e_prereg.md
r6.1 (строки 55–120). Код: `experiments/at2/AT2e.py`.

**Провенанс:** script_sha в header `82eedb7c961db8af39b3bc49ff21dba97f36ee431bbdcf1bee38b91817a42927`
= sha256(кода) на диске ✓ (заявленный 82eedb7c). log_md5 header = md5(лога на диске)
`20b42c19…` ✓. Смок: 21× SMOKE PASS + AT2E_SMOKE_DONE (results/AT2e/at2e_smoke_r5.log) ✓.

## 1. Headline: SCRATCHPAD_CANDIDATE — СОВПАДЕЛО
- `verdicts.global` = `global_under_r5_2_tree` = `global_under_r6_tree` = SCRATCHPAD_CANDIDATE.
- Пересчёт по cells: FOUND 4 (c0 wiki, c8 wiki, c14 chat, c15 chat); SHO 7 (c1 wiki, c2 math,
  c5 code, c6 chat, c7 chat, c10 math, c12 code); NT 5 (c3 math, c4 code, c9 wiki, c11 math, c13 code).
- FOUND+SHO = 11 в 4 доменах: wiki (c0,c1,c8), math (c2,c10), code (c5,c12), chat (c6,c7,c14,c15)
  = {chat, code, math, wiki} ✓. n_found 4 ≥ 2, docs 4 ≥ 2 ✓.
- Сводка-консистентность: per_cell сводки = per_cell артефакта (побитово), все счётчики
  (n_found/n_sho/n_found_sho/n_not_testable/n_ok8/n_pg/n_red/n_not_found/docs_found) совпадают,
  split primary=16 / recovery=3 ✓.

## 2. c1 — заранее объявленное правило — СОВПАДЕЛО (воспроизведено из артефакта)
Пересчёт гейта r6.1 (KAPPA_ABS=0.5, S_FLOOR_NOISE=3, окно {1,2,4,8}, floor_q=1.332860e-11,
q/κ из `verify.per_amp.a_hi`, A из `verify.s_floor.analytic_per_k`, S из `verify.s_floor.per_k`):
- k4: s=0.0707 ≤ 0.5 → абс. порог первый, skip (как требует TZ «расхождение только при s_k>0.5»).
- k7: s=0.8393; thr_a=3·0.14984·fl/max(q7,fl)=0.0438 → pass; thr_e=3·4.77274·fl/…=1.0323 → fail
  → расхождение, k7 вне окна → report-only. Артефакт: `kappa_analytic_disagree_k=[7]` ✓, blocked=False ✓.
- k8: s=|2κ8−q8|/max(q8,fl) = |2·1.31385e-11−1.70011e-11|/1.70011e-11 = **0.545609** (заявлено 0.5456 ✓);
  Q8 = q8/fl = **1.2755** (заявлено 1.276 ✓); A8 = **0.580904** (заявлено 0.581 ✓, ≥ 0.265);
  S8 = **5.985117** (заявлено 5.9851 ✓); thr_a = 3·0.580904/1.2755 = 1.3663; thr_e = 3·5.985117/1.2755 = 14.0768.
  s8 ниже ОБОИХ → шумовой. Артефакт: `kappa_noise_unresolved_k=[8]` ✓.
- Итог: flags все False, blocked=False, mode=normal → c1 = SHO ✓. Заранее заявленная ветка
  TZ r12 §2 (A8 ≥ 0.265 → k8 шумовой → c1 остаётся SHO) сработала ровно как объявлено.
  Прим.: заявленные в TZ числовые якоря (s8=0.6062, thr_e=6.24) отличаются от фактических
  (0.5456, 14.08) — объявлялась ветка, не числа; ветка воспроизведена.

## 3. c9 — новый механизм двойного порога — СОВПАДЕЛО
- s8 = **4.2054** (заявлено 4.21 ✓) > thr_a = 3·A8·fl/max(q8,fl) = **1.5387** (заявлено 1.54 ✓,
  аналитика пройдена); s8 < thr_e = 3·S8·fl/… = **13.2689** (заявлено 13.27 ✓, эмпирика не).
  → расхождение в окне {8} → blocked=True → NOT_TESTABLE. Артефакт: `kappa_blocked=true`,
  `analytic_disagree_k=[8]`, `fail_cause=kappa_blocked_window` ✓. L1=0.0052, L2=1.9971 —
  оба в норме, NT исключительно от κ-гейта (r4: SHO → r5: NT — новый механизм) ✓.

## 4. c4 — L2_below_band — СОВПАДЕЛО
- r5: L1=0.0608 (≤0.10), **L2=1.843410 < 1.9** → `fail_cause=L2_below_band`, ok=False → NT ✓.
  (р4: L2=1.9607 в банде → ok=True → FOUND — сверено с r4-артефактом.)
- v* другой: λ_vstar r5 = **35.9571** vs r4 = **25.590** (заявлено 35.96 vs 25.59 ✓);
  ascent: stop=**power_limit**, stop_iter=**16**, len(traj)=16, converged=False,
  rel_gn_last (traj[-2]) = 0.6652 ✓.

## 5. c15 SHO→FOUND — СОВПАДЕЛО (механизм: rank-K2 тест, не pos-spec и не κ)
- r4: K2-rank {'0.001':1, '0.01':2, '0.05':4} → rank1_k2=1 <2 → SHO.
  r5: K2-rank {'0.001':1, '0.01':1, '0.05':4} → rank1_k2=2 → FOUND.
- Движок: v* сместился (ascent 16 ит.: λ_K1 19.55→30.37, λ_K1_t' 0.0524→0.0573) → другие q-пробы →
  K2-rank при τ=0.01 с 2 на 1. НЕ pos-spec (screen_ok=True в обоих прогонах), НЕ κ (флагов нет ни в r4
  ни в r5; в r4 pos_spec.kappa_flags_tprime[4]=true — но tree-функция от него не зависит,
  cell_verdict использует только rank/ρ/screen/stage1d), stage1d gate pass=True в обоих.

## 6. c6 NT→SHO — СОВПАДЕЛО (механизм: L2 вошёл в банду, не κ)
- r4: L2=1.7665 (below-band) → linear fail → NT. r5: **L2=1.906452 ∈ [1.9,2.1]** → linear ok.
  Дальше 1d-ветка: screen_ok=True, stage1d pass=True, rank1_k2=1 (K2-rank {1,2,3}) → SHO.
- Движок: v* (ascent 16 ит.: λ 3.3866→5.6964) → другие q_t → L2. НЕ κ-распорог
  (κ-флаги false в обоих прогонах, blocked=False в обоих).

## 7. S_floor — 18 направлений — СОВПАДЕЛО
- Все 16 primary: `n_dirs=18`, `probe_md5s`=17 (v* + 16 gQR; vstar_probe_md5 = probe_md5s[0]),
  `analytic_per_k` — все 9 k, `degenerate_k` — **0 клеток** (R1-гард ни разу не сработал;
  сводка `n_sfloor_degenerate_cells=0` согласуется).
- Уникальность md5: 272/272 уникальны (16 клеток × 17), повторов нет; в клетке — 17 уникальных.
- Детерминизм «два прогона»: в артефакте ОДИН прогон — второй прогон для сверки
  **НЕ ПРОВЕРЕНО** (недоступно из артефакта; уникальность md5 выше — косвенный признак).

## 8. N_ASCENT 16 — СОВПАДЕЛО (косметика: диапазон)
- 16/16 primary (и 3/3 recovery): `ascent_stop=power_limit`, `stop_iter=16`, len(traj)=16;
  rel_gn_last (последний измеренный, traj[-2] при power-limit) — **16/16 не-null** и в артефакте,
  и в сводке (ascent_table.t_ascent). Все ≫ 1e-6 → «power-limited, не сошлось», ограничение
  раунда по TZ r6.1 (в); перепуск 3-го раза не бюджетировать — учтено (смета (д) — без него).
- Косметика: промпт-заявленный диапазон «0.40–0.68» — фактический **0.3968…0.7650**
  (c3=0.7650, c11=0.6961, c7=0.6895, c8=0.6837 выше 0.68; c1=0.3968 чуть ниже 0.40).
  Вывод «не сошлось» не меняется.

## 9. Детерминизм vs r4-нерасширенные ветки — СОВПАДЕЛО
- baseline md5: `af9f6341…` — идентичен r4↔r5; b0j0/b0j1/floor md5 (det_main) — идентичны;
  per-cell det_md5 (b0j0_hi/b0j1_hi) — 16/16 идентичны r4↔r5.
- floor_global: r5 = r4 = **1.3328599113450012e-11** (1.3329e-11), n_unique=16 в обоих ✓.
- c8: eps0 r4-main = r5-main = **5.025866e+00** (≈5.0259e+00 — как заявлено); b0_qt_alo_median
  r4 = r5 = **9.4908841134e-08** ✓. Значение смока 5.027096e+00 (smoke r4 И smoke r5 — одинаково) —
  известное расхождение smoke-vs-main: у смока другой b0 (sha bbfad6f2… vs main d22882fa…),
  расхождение присутствует и в r4 — не нарушение детерминизма r5.
- verify_a_hi md5: 0/16 идентичных — ОЖИДАЕМО и проверено: шаги ascent 1–8 побитово идентичны
  r4↔r5 (v_sha256 совпадают, 16/16 клеток), в r4 все 16 клеток power_limit на i=8 с монотонно
  растущим λ (argmax=8), в r5 argmax=16 (λ продолжает расти) → v* меняется в каждой клетке
  ⇒ verify-ветка изменилась по дизайну (16 ит.), а не из-за дрейфа.
- det_main.all_ok=true в обоих прогонах.

## 10. Сводка-фиксы r12 — СОВПАДЕЛО
- `kappa_scope_counterfactual.unchanged_n` = **14**, changes = {c1, c9} → 14+2 = **16** = len(cells_p)
  ✓ (r4-баг 17 устранён; код: `len(cells_p) - len(ks_changes)`). counts_under_M2 {found 5, sho 6,
  nt 5, pg 0} — сумма 16 ✓ (пересчёт: c1 SHO→NT, c9 NT→FOUND по правилу «flags∪noise в окне блокирует»).
- `tprime_gain_margin_na` = **true** ✓; max_needed_tprime = 0.1194 ≤ 1 ✓; значение сохранено
  (tprime_gain_margin = 71.41, components — c5 min_full_gain=8.53, c7 max_needed=0.1194).
- `property` — r5-текст: «…r4/r5 — все t'-подъёмы полные (нет PG, нет early-stop) — текущие
  FOUND/SHO робастны тривиально; tprime_gain_margin — N/A…» ✓ (r3-формулировка «нижняя граница»
  заменена; tprime_early_stop_n=0, pg_upper_bound_gap=[] — согласуется).
- `fail_cause` по NT-клеткам (linear_gate_decomp, сверено с артефактом побитово):
  c9 = **kappa_blocked_window** ✓, c13 = **kappa_blocked_window** ✓, c4 = **L2_below_band** ✓
  (c3/c11: mode=denom_below_floor, fail через denom_gate/fallback — fail_cause=None, не заявлялось).
- `rel_gn_last` 16/16 не-null в ascent_table (t_ascent) ✓ (значения = артефакт, напр. c0 0.54583).

## 11. Recovery: 3 записи — СОВПАДЕЛО
- cells: ровно 3 записи `amplitude_grid=recovery` (c9 wiki, c4 code, c13 code), все NT;
  `verdicts.per_cell` строится из cells_p (16 primary) — проверено по коду (verdict_detail:
  все счётчики `*_p`; split {primary:16, recovery:3}); recovery отдельно: per_cell_recovery +
  global_recovery (n_cells=3, n_found_sho=0, note «не входит в глобальный вердикт — первичная
  сетка только») ✓. Сводка воспроизводит то же (n_recovery_cells=3, per-cell совпадает) ✓.
  n_not_testable=5 — только primary (3 recovery-NT не засчитаны) ✓.

## 12. Тайминг — СОВПАДЕЛО (факт по смете)
- header: started 14:29:34.449205 → finished 15:55:44.217930 = 5169.8 s = **86.16 мин**
  (заявлено 86.2 ✓; duration_s=5169.8 — ровно). Sмета TZ r6.1 (д): ~71 мин main (консервативно)
  → факт **+15.2 мин (+21%) к main-бюджету**. Зафиксировано как факт; canary в эту wall не входит
  (header.canary=null, canary — в T4-обёртке). Не MAJOR (смета помечена «консервативно»,
  T4-время — не научный результат), но пересмотр 170 ф.-э./мин на r6+ имеет смысл.

## NOTES
- **НЕ ПРОВЕРЕНО:** детерминизм «два прогона» S_floor — в артефакте один прогон;
  проверена только уникальность/отсутствие повторов 272 md5 (272/272).
- Косметика: (а) промпт-диапазон rel_gn_last «0.40–0.68» → факт 0.3968…0.7650 (п.8);
  (б) TZ-якоря c1 (s8=0.6062, thr_e=6.24) → факт 0.5456/14.08 — ветка объявлена верно, числа нет;
  (в) smoke-vs-main eps0 c8 (5.0271 vs 5.0259) — предсуществует в r4, другой b0-база смока.
- НЕ ПРОВЕРЕНО (в рамках spot-check): полный пересчёт S_floor по 18 направлениям
  (forward-зависимо, только структура и md5 проверены); secondary_k2/nonlin_probe/cext_ref;
  stage1b (4 null-клетки: verdict в stage1b — не пересчитывался, headline по primary сверен).
- Смок р5: 21 PASS, AT2E_SMOKE_DONE — сверено.
- MAJOR-критерии: headline-числа = пересчёт ✓; правило c1 воспроизведено из артефакта ✓;
  детерминизм общих веток r4↔r5 цел (baseline/b0/floor/первые 8 ascent-шагов) ✓;
  κ-гейт: формула TZ (двойной порог, abs-first, окно) = результат в артефакте (c1, c9 пересчтены
  посимвольно) ✓; сводка = артефакт (побитово по всем счётчикам/per_cell/fail_cause) ✓.
  Мажорных расхождений нет.

## VERDICT: PASS

Все 12 пунктов: СОВПАДЕЛО (п.7 — детерминизм «два прогона» НЕ ПРОВЕРЕНО, структурная проверка
пройдена; п.12 — факт +15 мин к консервативной смете зафиксирован). Косметика — в NOTES,
не блокирует коммит.

REVIEW_ARTIFACT_R5_DONE
